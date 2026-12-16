"""CPU contracts for action-time caches and disjoint PPO/XY learning phases."""

from copy import deepcopy
import json
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from skrl.utils.spaces.torch import flatten_tensorized_space
import test_paper_visual_pos_aux_offline as visual

base = visual.base
runtime = visual.runtime
VARIANTS = ('vtp_visual_pos_sup', 'vtp_weighted_concat_visual_pos_sup')
update = base.bootstrap.offline_module('methods.visual_pos_supervised.update')


def model(variant=VARIANTS[0]):
    return base.models.make_actor(*base.spaces(visual.dims(variant)), 'cpu',
                                 runtime.agent_configuration('VTP', variant)['models']['policy'])


def agent(variant=VARIANTS[0], training=True):
    space, action = base.spaces(visual.dims(variant))
    cfg = runtime.agent_configuration('VTP', variant)
    cfg['agent'].update(rollouts=4, mini_batches=2, visual_supervised_microbatch_size=3)
    cfg['agent']['experiment'].update(write_interval=0, checkpoint_interval=0)
    encoders = visual.frozen_encoder()
    wrapped = SimpleNamespace(observation_space=space, action_space=action, num_envs=2,
        num_agents=1, device='cpu', unwrapped=SimpleNamespace(encoders=encoders))
    learner = runtime.build_agent(wrapped, cfg, training=training, manifest={'test': True})
    learner.init(trainer_cfg={'timesteps': 4})
    learner.set_running_mode('train' if training else 'eval')
    return learner, encoders


def collect(learner):
    records = []
    for step in range(4):
        states = flatten_tensorized_space(visual.sample())
        with torch.no_grad():
            actions, log_prob, outputs = learner.act(states, step, 4)
        features = outputs['visual_features'].clone()
        learner.record_transition(states, actions, torch.ones(2, 1), states,
            torch.zeros(2, 1, dtype=torch.bool), torch.zeros(2, 1, dtype=torch.bool), {}, step, 4)
        records.append((states.clone(), actions.clone(), log_prob.clone(), features))
    return records


def snapshot(parameters):
    return [p.detach().clone() for p in parameters]


def unchanged(before, parameters):
    return all(torch.equal(a, b) for a, b in zip(before, parameters))


class SupervisedVisualTests(unittest.TestCase):
    def test_registration_six_tasks_physics_and_original_config_contracts(self):
        captured = {}
        stubs = {'gymnasium': SimpleNamespace(register=lambda **kw: captured.update({kw['id']: kw})),
                 'isaaclab.utils': SimpleNamespace(configclass=lambda cls: cls),
                 'paper_grasping_offline.scene': SimpleNamespace(PaperGraspCfg=type('Cfg', (), {}))}
        specs = [s for s in base.protocol.CURRENT_TASKS.values() if s.policy_variant in VARIANTS]
        self.assertEqual(len(specs), 6)
        for spec in specs:
            method = visual.methods.get_method(spec.policy_variant)
            with patch.dict('sys.modules', stubs):
                method.register_task(spec)
                cfg = pickle.loads(pickle.dumps(captured[spec.task_id]['kwargs']['env_cfg_entry_point']()))
            self.assertEqual(cfg.task_id, spec.task_id)
            self.assertFalse({'scene', 'action_space', 'success_height', 'reach_weight'} & vars(type(cfg)).keys())
            self.assertEqual(sum(visual.dims(spec.policy_variant).values()), 13367)
            self.assertEqual(base.protocol.episode_steps(spec.reward_version), 150)
            self.assertEqual(len(base.protocol.evaluation_grid(spec.reward_version)), 1300)
            self.assertFalse(set(spec.actor_keys) & (set(base.protocol.CRITIC_DIMS) | {'aux_object_xy'}))
            old = runtime.agent_configuration('VTP', visual.VARIANTS[VARIANTS.index(spec.policy_variant)])
            new = runtime.agent_configuration('VTP', spec.policy_variant)
            for key in ('rollouts', 'learning_epochs', 'mini_batches', 'learning_rate',
                        'visual_learning_rate', 'ratio_clip', 'discount_factor', 'lambda'):
                self.assertEqual(new['agent'][key], old['agent'][key])
            self.assertEqual(new['agent']['visual_learning_epochs'], 1)
        from training_dashboard.catalog import Catalog
        catalog = Catalog(base.REPO)
        for variant in VARIANTS:
            self.assertEqual(sum(s.policy_variant == variant for s in catalog.tasks.values()), 3)

    def test_action_and_alpha_match_original_fusions_and_labels_are_hidden(self):
        for variant, old_variant in zip(VARIANTS, visual.VARIANTS):
            torch.manual_seed(7)
            new = model(variant)
            torch.manual_seed(7)
            old = visual.model(old_variant)
            self.assertEqual(new.mlp[0].in_features, visual.methods.get_method(variant).ACTOR_INPUT_DIM)
            obs = visual.sample()
            for training in (True, False):
                new.train(training); old.train(training)
                mu, _, output = new.compute({'states': obs})
                expected, _, expected_output = old.compute({'states': obs})
                torch.testing.assert_close(mu, expected, rtol=0, atol=0)
                torch.testing.assert_close(output['alpha_values'], expected_output['alpha_values'], rtol=0, atol=0)
                changed = deepcopy(obs)
                changed['aux_object_xy'].fill_(100)
                for key in base.protocol.CRITIC_DIMS:
                    changed[key].fill_(100)
                torch.testing.assert_close(new.compute({'states': changed})[0], mu, rtol=0, atol=0)
            self.assertFalse(output['visual_features'].requires_grad)

    def test_cache_is_exact_action_forward_aligned_with_ring_and_minibatches(self):
        learner, _ = agent()
        records = collect(learner)
        self.assertEqual(learner.memory.memory_index, 0)
        cache = learner.memory.get_tensor_by_name('visual_features')
        for i, (_, _, _, features) in enumerate(records):
            torch.testing.assert_close(cache[i], features, rtol=0, atol=0)
        self.assertFalse(cache.requires_grad)
        batches = learner.memory.sample_all(names=['states', 'actions', 'log_prob', 'visual_features'], mini_batches=2)
        for states, actions, log_prob, features in batches:
            with patch.object(learner.policy, 'encode_vision', side_effect=AssertionError('PPO re-encoded images')):
                with torch.no_grad():
                    _, actual, _ = learner.policy.act({'states': learner._state_preprocessor(states),
                        'taken_actions': actions, 'visual_features': features}, role='policy')
            torch.testing.assert_close(actual, log_prob, rtol=1e-5, atol=1e-5)

    def test_ppo_never_calls_cnn_or_updates_visual_parameters(self):
        for variant in VARIANTS:
            learner, _ = agent(variant)
            collect(learner); learner.set_mode('train')
            before = snapshot(learner.visual_parameters)
            policy_before = snapshot(learner.ppo_parameters)
            batches = update.prepare_batches(learner)
            with patch.object(learner.policy, 'encode_vision', side_effect=AssertionError('CNN in PPO')):
                update.update_policy(learner, batches)
            self.assertTrue(unchanged(before, learner.visual_parameters))
            self.assertTrue(all(p.grad is None for p in learner.visual_parameters))
            self.assertFalse(unchanged(policy_before, learner.ppo_parameters))
            self.assertEqual(learner.tracking_data['Performance / PPO optimizer steps per update'][-1], 8)
            self.assertFalse(learner.supervised_optimizer.state)

    def test_supervision_updates_only_cnn_and_position_head_and_fixed_bn(self):
        for variant in VARIANTS:
            learner, frozen = agent(variant)
            collect(learner); learner.set_mode('train')
            batches = update.prepare_batches(learner)
            before = snapshot(learner.ppo_parameters)
            visual_before = snapshot(learner.visual_parameters)
            cnn_before = snapshot(learner.policy.vision_encoder.parameters())
            head_before = snapshot(learner.policy.position_head.parameters())
            frozen_before = base.artifacts.state_hash(frozen.state_dict())
            bn = {k: v.clone() for k, v in learner.policy.state_dict().items()
                  if 'running_' in k or 'num_batches_tracked' in k}
            update.update_visual(learner, batches)
            self.assertTrue(unchanged(before, learner.ppo_parameters))
            self.assertTrue(all(p.grad is None for p in learner.ppo_parameters))
            self.assertFalse(unchanged(visual_before, learner.visual_parameters))
            self.assertFalse(unchanged(cnn_before, learner.policy.vision_encoder.parameters()))
            self.assertFalse(unchanged(head_before, learner.policy.position_head.parameters()))
            self.assertEqual(base.artifacts.state_hash(frozen.state_dict()), frozen_before)
            for key, value in bn.items():
                torch.testing.assert_close(learner.policy.state_dict()[key], value, rtol=0, atol=0)
            self.assertEqual(learner.tracking_data['Performance / Visual supervised samples per update'][-1], 8)
            self.assertEqual(learner.tracking_data['Performance / Visual supervised optimizer steps per update'][-1], 2)

    def test_full_update_order_next_rollout_and_two_optimizer_checkpoint_restore(self):
        for variant in VARIANTS:
            learner, _ = agent(variant)
            collect(learner); learner.set_mode('train')
            order = []
            policy_update, visual_update = update.update_policy, update.update_visual
            def policy_phase(*args):
                order.append('ppo'); return policy_update(*args)
            def visual_phase(*args):
                order.append('visual'); return visual_update(*args)
            with patch.object(update, 'update_policy', side_effect=policy_phase), \
                 patch.object(update, 'update_visual', side_effect=visual_phase):
                learner._update(3, 4)
            self.assertEqual(order, ['ppo', 'visual'])
            self.assertTrue(learner.optimizer.state and learner.supervised_optimizer.state)
            learner.set_mode('eval')
            states = flatten_tensorized_space(visual.sample())
            with torch.no_grad():
                expected = learner.act(states, 4, 8)[2]
            with tempfile.TemporaryDirectory() as temporary:
                checkpoint = Path(temporary)/'agent.pt'
                learner.save(str(checkpoint))
                saved = torch.load(checkpoint, weights_only=False)
                self.assertIn('supervised_optimizer', saved)
                restored, _ = agent(variant, training=True)
                restored.load(str(checkpoint)); restored.set_mode('eval')
                with torch.no_grad():
                    actual = restored.act(states, 4, 8)[2]
                torch.testing.assert_close(actual['mean_actions'], expected['mean_actions'], rtol=0, atol=0)
                torch.testing.assert_close(actual['visual_features'], expected['visual_features'], rtol=0, atol=0)
                self.assertEqual(len(restored.supervised_optimizer.state), len(learner.supervised_optimizer.state))
                self.assertEqual({int(s['step']) for s in restored.optimizer.state.values()}, {8})
                self.assertEqual({int(s['step']) for s in restored.supervised_optimizer.state.values()}, {2})
                collect(restored); restored.set_mode('train'); restored._update(7, 8)
                self.assertEqual({int(s['step']) for s in restored.optimizer.state.values()}, {16})
                self.assertEqual({int(s['step']) for s in restored.supervised_optimizer.state.values()}, {4})

    def test_supervised_loss_has_no_action_network_dependency(self):
        actor = model().train()
        states = flatten_tensorized_space(visual.sample())
        before = actor.position_objective(states)[0]
        with torch.no_grad():
            for name, parameter in actor.named_parameters():
                if not name.startswith(('vision_encoder.', 'position_head.')):
                    parameter.add_(1)
        torch.testing.assert_close(actor.position_objective(states)[0], before, rtol=0, atol=0)

    def test_manifest_restore_and_cross_method_checks_keep_supervised_contract(self):
        for variant in VARIANTS:
            spec = next(s for s in base.protocol.CURRENT_TASKS.values()
                        if s.policy_variant == variant and s.object_name == 'Cuboid')
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); predictor = root/'predictor.pt'
                torch.save({'fixture': True}, predictor)
                cfg = visual.SavedConfig(task_id=spec.task_id, policy_variant=variant, modality='VTP',
                    reward_version=4, seed=42, scene=SimpleNamespace(num_envs=2),
                    sim=SimpleNamespace(device='cpu'), encoder_artifact='',
                    occlusion_predictor=str(predictor), evaluation=False)
                env = SimpleNamespace(cfg=cfg, encoders=visual.frozen_encoder(), scene_hash='scene',
                                      scene_identity={}, perception_execution={})
                run = root/'run'; run.mkdir()
                manifest = runtime.save_run(env, runtime.agent_configuration('VTP', variant), run, ['test'], 4)
                learning = manifest['visual_encoder']['learning']
                self.assertEqual(learning['visual_learning_epochs'], 1)
                self.assertFalse(learning['ema'])
                self.assertIn('no PPO', learning['objective'])
                self.assertEqual(learning['supervised_optimizer_storage'], 'checkpoint.supervised_optimizer')
                checkpoint = run/'checkpoints/agent_4.pt'; checkpoint.parent.mkdir()
                digest = torch.tensor(list(bytes.fromhex(base.artifacts.json_hash(manifest))), dtype=torch.uint8)
                torch.save({'paper_manifest': {'digest': digest}}, checkpoint)
                restored, configuration, loaded = runtime.restored_cfg(spec.task_id, checkpoint, evaluation=True)
                self.assertTrue(restored.evaluation)
                self.assertEqual(configuration['agent']['class'], 'SupervisedVisualPPO')
                self.assertEqual(loaded, manifest)
                old = next(s for s in base.protocol.CURRENT_TASKS.values()
                           if s.policy_variant == visual.VARIANTS[VARIANTS.index(variant)]
                           and s.object_name == 'Cuboid')
                with self.assertRaisesRegex(ValueError, 'task/version'):
                    base.artifacts.load_run(checkpoint, old.task_id)


if __name__ == '__main__':
    unittest.main()
