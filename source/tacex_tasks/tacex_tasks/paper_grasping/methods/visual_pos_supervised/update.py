"""Four cached-feature PPO epochs, then a separate position-only visual pass."""

import time
import torch
from torch import nn
from torch.nn import functional as F
from skrl import config
from skrl.resources.schedulers.torch import KLAdaptiveLR

from ..visual_pos_aux.microbatch_update import advantages_and_returns
from ...models import observations


def prepare_batches(agent):
    if not agent.memory.filled:
        raise RuntimeError('VisualPosSup updates require a complete rollout')
    with torch.no_grad(), torch.autocast(device_type=agent._device_type, enabled=agent._mixed_precision):
        agent.value.train(False)
        last_values, _, _ = agent.value.act(
            {'states': agent._state_preprocessor(agent._current_next_states.float())}, role='value')
        agent.value.train(True)
        last_values = agent._value_preprocessor(last_values, inverse=True)
    values = agent.memory.get_tensor_by_name('values')
    returns, advantages = advantages_and_returns(
        agent.memory.get_tensor_by_name('rewards'),
        agent.memory.get_tensor_by_name('terminated') | agent.memory.get_tensor_by_name('truncated'),
        values, last_values, agent._discount_factor, agent._lambda)
    agent.memory.set_tensor_by_name('values', agent._value_preprocessor(values, train=True))
    agent.memory.set_tensor_by_name('returns', agent._value_preprocessor(returns, train=True))
    agent.memory.set_tensor_by_name('advantages', advantages)
    return agent.memory.sample_all(names=[*agent._tensors_names, 'visual_features'],
                                   mini_batches=agent._mini_batches)


def update_policy(agent, batches):
    """Each tuple: states[B,D], actions[B,5], scalars[B,1], features[B,256]."""
    started = time.monotonic()
    agent.supervised_optimizer.zero_grad(set_to_none=True)
    totals, steps = {}, 0
    for epoch in range(agent._learning_epochs):
        divergences = []
        for states, actions, old_log_prob, old_values, target, advantages, features in batches:
            states = agent._state_preprocessor(states, train=not epoch)
            with torch.autocast(device_type=agent._device_type, enabled=agent._mixed_precision):
                _, log_prob, outputs = agent.policy.act(
                    {'states': states, 'taken_actions': actions, 'visual_features': features}, role='policy')
                difference = log_prob - old_log_prob
                with torch.no_grad():
                    kl = ((torch.exp(difference) - 1) - difference).mean()
                divergences.append(kl)
                if agent._kl_threshold and kl > agent._kl_threshold:
                    break
                ratio = torch.exp(difference)
                clipped = torch.clamp(ratio, 1-agent._ratio_clip, 1+agent._ratio_clip)
                policy_loss = -torch.min(advantages*ratio, advantages*clipped).mean()
                entropy_loss = (-agent._entropy_loss_scale*agent.policy.get_entropy(role='policy').mean()
                                if agent._entropy_loss_scale else policy_loss.new_zeros(()))
                prediction, _, _ = agent.value.act({'states': states}, role='value')
                if agent._clip_predicted_values:
                    prediction = old_values + torch.clamp(prediction-old_values,
                                                          -agent._value_clip, agent._value_clip)
                value_loss = agent._value_loss_scale*F.mse_loss(target, prediction)
                auxiliary = outputs['aux_loss'] if agent._aux_enabled else policy_loss.new_zeros(())
                loss = policy_loss + entropy_loss + value_loss + agent._aux_loss_scale*auxiliary
            agent.optimizer.zero_grad(set_to_none=True)
            agent.scaler.scale(loss).backward()
            if config.torch.is_distributed:
                agent.policy.reduce_parameters()
                agent.value.reduce_parameters()
            if agent._grad_norm_clip > 0:
                agent.scaler.unscale_(agent.optimizer)
                nn.utils.clip_grad_norm_(agent.ppo_parameters, agent._grad_norm_clip)
            agent.scaler.step(agent.optimizer)
            agent.scaler.update()
            steps += 1
            for name, value in {'policy': policy_loss, 'value': value_loss, 'entropy': entropy_loss,
                                'aux': auxiliary, 'alpha': outputs['alpha'],
                                'aux_reliability': outputs['aux_reliability_loss']}.items():
                totals[name] = totals.get(name, 0.) + value.detach().mean()
        if agent._learning_rate_scheduler:
            if isinstance(agent.scheduler, KLAdaptiveLR):
                mean_kl = torch.stack(divergences).mean()
                if config.torch.is_distributed:
                    torch.distributed.all_reduce(mean_kl, op=torch.distributed.ReduceOp.SUM)
                    mean_kl /= config.torch.world_size
                agent.scheduler.step(mean_kl.item())
            else:
                agent.scheduler.step()
    for name, label in (('policy', 'Loss / Policy loss'), ('value', 'Loss / Value loss'),
                        ('entropy', 'Loss / Entropy loss'), ('aux', 'Loss / Aux loss'),
                        ('aux_reliability', 'Loss / Aux reliability loss'), ('alpha', 'Policy / alpha')):
        if name in totals:
            agent.track_data(label, float(totals[name]/max(steps, 1)))
    agent.track_data('Policy / Standard deviation', agent.policy.distribution(role='policy').stddev.mean().item())
    agent.track_data('Performance / PPO update seconds', time.monotonic()-started)
    agent.track_data('Performance / PPO optimizer steps per update', steps)
    if agent._learning_rate_scheduler:
        agent.track_data('Learning / Learning rate', agent.scheduler.get_last_lr()[0])


def update_visual(agent, batches):
    started = time.monotonic()
    agent.optimizer.zero_grad(set_to_none=True)
    totals, samples, steps = {}, 0, 0
    for _ in range(agent.visual_learning_epochs):
        for batch in batches:
            raw_states = batch[0]
            count = raw_states.shape[0]
            agent.supervised_optimizer.zero_grad(set_to_none=True)
            for part in raw_states.split(agent.visual_microbatch_size):
                with torch.autocast(device_type=agent._device_type, enabled=agent._mixed_precision):
                    loss, metrics = agent.policy.position_objective(part)
                # Uneven final chunks contribute their fraction of the full
                # minibatch MSE; clip/Adam occur once per original minibatch.
                agent.scaler.scale(loss * (part.shape[0]/count)).backward()
                for name, value in metrics.items():
                    totals[name] = totals.get(name, 0.) + value*part.shape[0]
                samples += part.shape[0]
            if config.torch.is_distributed:
                agent.policy.reduce_parameters()
            if agent._grad_norm_clip > 0:
                agent.scaler.unscale_(agent.supervised_optimizer)
                nn.utils.clip_grad_norm_(agent.visual_parameters, agent._grad_norm_clip)
            agent.scaler.step(agent.supervised_optimizer)
            agent.scaler.update()
            steps += 1
    for name, value in totals.items():
        agent.track_data(f'Auxiliary / {name}', float(value/max(samples, 1)))
    # A small fixed rollout subset measures encoder drift, not held-out accuracy.
    raw = batches[0][0][:agent.visual_microbatch_size]
    old = batches[0][-1][:raw.shape[0]]
    with torch.no_grad():
        new = agent.policy.encode_vision(observations(raw, agent.policy.observation_space)['third_rgb32'])
        relative_change = (new-old).norm(dim=-1)/(old.norm(dim=-1)+1e-8)
    agent.track_data('Auxiliary / visual_feature_relative_change', relative_change.mean().item())
    agent.track_data('Performance / Visual supervised update seconds', time.monotonic()-started)
    agent.track_data('Performance / Visual supervised optimizer steps per update', steps)
    agent.track_data('Performance / Visual supervised samples per update', samples)


def update(agent):
    started = time.monotonic()
    if agent._device_type == 'cuda':
        torch.cuda.reset_peak_memory_stats(agent.device)
    batches = prepare_batches(agent)
    update_policy(agent, batches)
    # The encoder stays fixed throughout collection and every PPO epoch.
    # Only now update it; the next rollout sees the resulting new features.
    update_visual(agent, batches)
    agent._has_method_metrics = True
    agent.track_data('Performance / Total update seconds', time.monotonic()-started)
    if agent._device_type == 'cuda':
        agent.track_data('Performance / CUDA peak allocated GiB', torch.cuda.max_memory_allocated(agent.device)/2**30)
        agent.track_data('Performance / CUDA peak reserved GiB', torch.cuda.max_memory_reserved(agent.device)/2**30)
