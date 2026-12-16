"""Full-minibatch PPO objectives with bounded activation memory and no CNN replay.

Only the VisualPosAux throughput profile opts in. Each original minibatch has
one normalization update, one gradient clip and one Adam step. Uneven final
microbatches are weighted by sample count. Fixed BN/dropout-free models keep
the objective independent of the partition (floating reductions may differ).
"""

import itertools
import time
import torch
from torch import nn
from torch.nn import functional as F
from skrl import config
from skrl.resources.schedulers.torch import KLAdaptiveLR


def advantages_and_returns(rewards, dones, values, last_values, discount, gae_lambda):
    # [T,N,1], exactly the original PaperPPO GAE/bootstrap convention.
    advantages = torch.zeros_like(rewards)
    advantage = 0
    for i in reversed(range(rewards.shape[0])):
        next_value = values[i+1] if i < rewards.shape[0]-1 else last_values
        advantage = rewards[i]-values[i] + discount*(~dones[i])*(next_value+gae_lambda*advantage)
        advantages[i] = advantage
    returns = advantages + values
    advantages = (advantages-advantages.mean())/(advantages.std()+1e-8)
    return returns, advantages


def microbatch_backward(agent, states, actions, old_log_prob, old_values, returns, advantages,
                        microbatch_size):
    """Inputs [B,D]; states are already preprocessed once for the whole B.

    Accumulate weighted scalar losses and gradients; do not step/clip here.
    No minibatch-level statistics or cross-sample auxiliary objectives are used.
    """
    count = states.shape[0]
    totals, aux_metrics, policy_metrics = {}, {}, {}
    for start in range(0, count, microbatch_size):
        end = min(start+microbatch_size, count)
        part = slice(start,end)
        weight = (end-start)/count
        with torch.autocast(device_type=agent._device_type, enabled=agent._mixed_precision):
            _, log_prob, outputs = agent.policy.act(
                {'states':states[part], 'taken_actions':actions[part]}, role='policy')
            difference = log_prob-old_log_prob[part]
            with torch.no_grad():
                kl = ((torch.exp(difference)-1)-difference).mean()
            ratio = torch.exp(difference)
            surrogate = advantages[part]*ratio
            clipped = advantages[part]*torch.clamp(ratio,1-agent._ratio_clip,1+agent._ratio_clip)
            policy_loss = -torch.min(surrogate,clipped).mean()
            entropy_loss = (-agent._entropy_loss_scale*agent.policy.get_entropy(role='policy').mean()
                            if agent._entropy_loss_scale else policy_loss.new_zeros(()))
            predicted,_,_ = agent.value.act({'states':states[part]},role='value')
            if agent._clip_predicted_values:
                predicted = old_values[part]+torch.clamp(predicted-old_values[part],
                                                        -agent._value_clip,agent._value_clip)
            value_loss = agent._value_loss_scale*F.mse_loss(returns[part],predicted)
            auxiliary = outputs['aux_loss'] if agent._aux_enabled else policy_loss.new_zeros(())
            total = policy_loss+entropy_loss+value_loss+agent._aux_loss_scale*auxiliary
        agent.scaler.scale(total*weight).backward()
        values = {'policy':policy_loss, 'value':value_loss, 'entropy':entropy_loss, 'kl':kl,
                  'aux':auxiliary, 'aux_reliability':outputs.get('aux_reliability_loss',0.)}
        if 'alpha' in outputs:
            values['alpha'] = outputs['alpha']
        for name,value in values.items():
            detached = value.detach() if torch.is_tensor(value) else states.new_tensor(value)
            totals[name] = totals.get(name,0.)+detached.mean()*weight
        if agent._aux_enabled:
            for name,value in outputs.get('aux_metrics',{}).items():
                aux_metrics[name] = aux_metrics.get(name,0.)+value.detach().mean()*weight
        for name,value in outputs.get('policy_metrics',{}).items():
            policy_metrics[name] = policy_metrics.get(name,0.)+value.detach().mean()*weight
    return totals, aux_metrics, policy_metrics


def update(agent, timestep, timesteps):
    started = time.monotonic()
    if agent._device_type == 'cuda':
        # No synchronization/timing probes in the hot path. Peak allocator
        # counters are cheap and cover this update's weights/cache/activations.
        torch.cuda.reset_peak_memory_stats(agent.device)
    with torch.no_grad(), torch.autocast(device_type=agent._device_type, enabled=agent._mixed_precision):
        agent.value.train(False)
        last_values,_,_ = agent.value.act(
            {'states':agent._state_preprocessor(agent._current_next_states.float())},role='value')
        agent.value.train(True)
        last_values = agent._value_preprocessor(last_values,inverse=True)
    returns,advantages = advantages_and_returns(
        agent.memory.get_tensor_by_name('rewards'),
        agent.memory.get_tensor_by_name('terminated') | agent.memory.get_tensor_by_name('truncated'),
        agent.memory.get_tensor_by_name('values'),last_values,agent._discount_factor,agent._lambda)
    values = agent.memory.get_tensor_by_name('values')
    agent.memory.set_tensor_by_name('values',agent._value_preprocessor(values,train=True))
    agent.memory.set_tensor_by_name('returns',agent._value_preprocessor(returns,train=True))
    agent.memory.set_tensor_by_name('advantages',advantages)
    batches = agent.memory.sample_all(names=agent._tensors_names,mini_batches=agent._mini_batches)
    totals,aux_totals,policy_totals,steps = {},{},{},0
    for epoch in range(agent._learning_epochs):
        divergences=[]
        for states,actions,old_log_prob,old_values,target,adv in batches:
            # Preserve the original first-epoch, full-minibatch running-stat update.
            states=agent._state_preprocessor(states,train=not epoch)
            agent.optimizer.zero_grad()
            metrics,aux,policy=microbatch_backward(agent,states,actions,old_log_prob,old_values,
                                                   target,adv,agent.update_microbatch_size)
            divergences.append(metrics['kl'])
            if agent._kl_threshold and metrics['kl']>agent._kl_threshold:
                agent.optimizer.zero_grad()
                break
            if config.torch.is_distributed:
                agent.policy.reduce_parameters()
                if agent.policy is not agent.value:
                    agent.value.reduce_parameters()
            if agent._grad_norm_clip>0:
                agent.scaler.unscale_(agent.optimizer)
                nn.utils.clip_grad_norm_(itertools.chain(agent.policy.parameters(),agent.value.parameters()),
                                         agent._grad_norm_clip)
            agent.scaler.step(agent.optimizer)
            agent.scaler.update()
            steps+=1
            for dest,source in ((totals,metrics),(aux_totals,aux),(policy_totals,policy)):
                for key,value in source.items():dest[key]=dest.get(key,0.)+value
        if agent._learning_rate_scheduler:
            if isinstance(agent.scheduler,KLAdaptiveLR):
                kl=torch.stack(divergences).mean()
                if config.torch.is_distributed:
                    torch.distributed.all_reduce(kl,op=torch.distributed.ReduceOp.SUM)
                    kl/=config.torch.world_size
                agent.scheduler.step(kl.item())
            else:agent.scheduler.step()
    count=max(steps,1)
    for key,label in (('policy','Loss / Policy loss'),('value','Loss / Value loss'),
                      ('entropy','Loss / Entropy loss'),('aux','Loss / Aux loss'),
                      ('aux_reliability','Loss / Aux reliability loss'),('alpha','Policy / alpha')):
        if key in totals:agent.track_data(label,float(totals[key]/count))
    for prefix,source in (('Auxiliary',aux_totals),('Policy',policy_totals)):
        for key,value in source.items():agent.track_data(f'{prefix} / {key}',float(value/count))
    agent._has_method_metrics=agent._has_method_metrics or bool(aux_totals or policy_totals)
    agent.track_data('Policy / Standard deviation',agent.policy.distribution(role='policy').stddev.mean().item())
    agent.track_data('Performance / PPO update seconds',time.monotonic()-started)
    agent.track_data('Performance / Optimizer steps per update',steps)
    if agent._device_type=='cuda':
        agent.track_data('Performance / CUDA peak allocated GiB',torch.cuda.max_memory_allocated(agent.device)/2**30)
        agent.track_data('Performance / CUDA peak reserved GiB',torch.cuda.max_memory_reserved(agent.device)/2**30)
    if agent._learning_rate_scheduler:
        agent.track_data('Learning / Learning rate',agent.scheduler.get_last_lr()[0])
