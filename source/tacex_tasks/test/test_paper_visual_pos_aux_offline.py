"""CPU contracts for trainable visual encoders; no Isaac, GPU or weight downloads."""

from copy import deepcopy
import json
from pathlib import Path
import pickle
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torchvision.models import resnet18
from skrl.utils.spaces.torch import flatten_tensorized_space

import test_paper_grasping_offline as base

runtime = base.bootstrap.offline_module('runtime')
methods = base.bootstrap.offline_module('methods')
encoders = base.bootstrap.offline_module('encoders')
visual = base.bootstrap.offline_module('methods.visual_pos_aux.observations')
optimization = base.bootstrap.offline_module('methods.visual_pos_aux.optimization')
VARIANTS = ('vtp_visual_pos_aux', 'vtp_weighted_concat_visual_pos_aux')


class SavedConfig(SimpleNamespace):
    def to_dict(self):
        return vars(self)


def dims(variant=VARIANTS[0]):
    return base.protocol.observation_dims('VTP', 4, variant)


def model(variant=VARIANTS[0]):
    obs_space, action_space = base.spaces(dims(variant))
    configuration = runtime.agent_configuration('VTP', variant)['models']['policy']
    return base.models.make_actor(obs_space, action_space, 'cpu', configuration)


def sample(n=2, variant=VARIANTS[0]):
    obs = base.sample_obs(n, dims(variant))
    obs['aux_object_xy'] = torch.tensor([[.60, .10], [.62, -.03]]).repeat((n+1)//2, 1)[:n]
    return obs


def frozen_encoder():
    # Exercise the actual encoder initializer, replacing only its network
    # download with random weights. This is a contract test, not a model result.
    with patch('torchvision.models.resnet18', side_effect=lambda **_: resnet18(weights=None)):
        return encoders.SelectiveEncoders('VTP', seed=42)


class VisualPositionTests(unittest.TestCase):
    def test_six_tasks_have_original_physics_action_and_fusion_contracts(self):
        specs = [s for s in base.protocol.METHOD_TASKS.values() if s.policy_variant in VARIANTS]
        self.assertEqual(len(specs), 6)
        captured = {}
        stubs = {'gymnasium': SimpleNamespace(register=lambda **kw: captured.update({kw['id']: kw})),
                 'isaaclab.utils': SimpleNamespace(configclass=lambda cls: cls),
                 'paper_grasping_offline.scene': SimpleNamespace(PaperGraspCfg=type('Cfg', (), {}))}
        with patch.dict(sys.modules, stubs):
            for spec in specs:
                method = methods.get_method(spec.policy_variant)
                method.register_task(spec)
                cfg = pickle.loads(pickle.dumps(captured[spec.task_id]['kwargs']['env_cfg_entry_point']()))
                self.assertEqual(cfg.task_id, spec.task_id)
                self.assertEqual(cfg.visual_pos_aux_actor_input_dim, method.ACTOR_INPUT_DIM)
                self.assertFalse({'action_space', 'scene', 'reach_weight', 'success_height'} & vars(type(cfg)).keys())
                self.assertEqual(sum(dims(spec.policy_variant).values()), 13367)
                self.assertEqual(base.protocol.episode_steps(spec.reward_version), 150)
                self.assertEqual(len(base.protocol.evaluation_grid(spec.reward_version)), 1300)
                self.assertFalse(set(spec.actor_keys) & (set(base.protocol.CRITIC_DIMS) | {'aux_object_xy', 'aux_occlusion_gt'}))
        for variant in VARIANTS:
            self.assertEqual({s.object_name for s in specs if s.policy_variant == variant}, set(base.protocol.OBJECTS))

    def test_only_new_methods_change_agent_and_preprocessing_configuration(self):
        for variant, original in zip(VARIANTS, ('default', 'vtp_weighted_concat')):
            old = runtime.agent_configuration('VTP', original)
            new = runtime.agent_configuration('VTP', variant)
            for key in ('rollouts', 'learning_epochs', 'mini_batches', 'ratio_clip', 'discount_factor', 'learning_rate'):
                self.assertEqual(new['agent'][key], old['agent'][key])
            self.assertEqual(new['agent']['visual_learning_rate'], 2.5e-5)
            self.assertEqual(new['models']['policy']['position_aux_weight'], 1.)
        self.assertEqual(runtime.agent_configuration('VTP')['agent']['class'], 'PaperPPO')

    def test_original_fusion_and_shared_initialization_are_preserved(self):
        for variant, original in zip(VARIANTS, ('default', 'vtp_weighted_concat')):
            torch.manual_seed(73)
            old = base.models.make_actor(*base.spaces(), 'cpu', runtime.agent_configuration('VTP', original)['models']['policy']).eval()
            torch.manual_seed(73)
            new = model(variant).eval()
            for key, value in old.state_dict().items():
                torch.testing.assert_close(new.state_dict()[key], value, rtol=0, atol=0)
            obs = sample(variant=variant)
            with torch.no_grad():
                features = new.encode_vision(obs['third_rgb32'])
                old_obs = {k: v for k, v in obs.items() if k not in ('third_rgb32', 'aux_object_xy')}
                old_obs['third_resnet'] = features
                torch.testing.assert_close(new.compute({'states': obs})[0], old.compute({'states': old_obs})[0])
            self.assertEqual(new.mlp[0].in_features, methods.get_method(variant).ACTOR_INPUT_DIM)

    def test_position_labels_are_current_local_xy_and_zero_during_evaluation(self):
        env = SimpleNamespace(num_envs=2, device='cpu', cfg=SimpleNamespace(evaluation=False),
            scene=SimpleNamespace(env_origins=torch.tensor([[0.,0.,0.],[2.,4.,0.]])),
            _can=SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.tensor([[.6,.1,.06],[2.6,4.1,.06]]))))
        labels = visual.position_labels(env)
        torch.testing.assert_close(labels, torch.tensor([[.6,.1],[.6,.1]]), atol=1e-6, rtol=0)
        env._can.data.root_pos_w[:, 0] += .02
        torch.testing.assert_close(visual.position_labels(env)[:, 0], labels[:, 0]+.02, atol=1e-6, rtol=0)
        env.cfg.evaluation = True
        self.assertEqual(torch.count_nonzero(visual.position_labels(env)), 0)

    def test_actual_environment_observation_hook_keeps_full_schema_and_hides_eval_labels(self):
        env_type = base.environment_class_without_isaac()
        obs = sample()
        vector3 = torch.zeros(2,3)
        quaternion = torch.tensor([[1.,0.,0.,0.]]).repeat(2,1)
        data = SimpleNamespace(root_pos_w=torch.tensor([[.6,.1,.06],[2.6,4.1,.06]]),
            root_quat_w=quaternion, root_lin_vel_w=vector3, root_ang_vel_w=vector3)
        robot = SimpleNamespace(joint_pos=torch.zeros(2,9),joint_vel=torch.zeros(2,9),
            body_link_pos_w=vector3[:,None],body_link_quat_w=quaternion[:,None],
            body_link_lin_vel_w=vector3[:,None],body_link_ang_vel_w=vector3[:,None])
        features = {k:v for k,v in obs.items() if k in methods.get_method(VARIANTS[0]).actor_keys(base.protocol.TACTILE_KEYS)
                    and k != 'proprio_obs'}
        env = SimpleNamespace(common_step_counter=7,_feature_step=7,_features=features,
            _previous_tcp=None,_previous_tcp_valid=torch.ones(2,dtype=torch.bool),
            _tcp_world=lambda:vector3,history=SimpleNamespace(pending=torch.zeros(2,dtype=torch.bool)),
            cfg=SimpleNamespace(policy_variant=VARIANTS[0],evaluation=False,observation_space=dims()),
            predictor=None,_robot=SimpleNamespace(data=robot),_can=SimpleNamespace(data=data),
            _body_idx=0,num_envs=2,device='cpu',legacy_contact_reward=False,
            scene=SimpleNamespace(env_origins=torch.tensor([[0.,0.,0.],[2.,4.,0.]])))
        result=env_type._get_observations(env)['policy']
        self.assertEqual({k:v.shape[1] for k,v in result.items()},dims())
        torch.testing.assert_close(result['aux_object_xy'],torch.tensor([[.6,.1],[.6,.1]]),rtol=0,atol=1e-6)
        env.cfg.evaluation=True
        self.assertEqual(torch.count_nonzero(env_type._get_observations(env)['policy']['aux_object_xy']),0)

    def test_xy_teacher_and_privileged_states_never_change_actions(self):
        for variant in VARIANTS:
            actor = model(variant)
            obs = sample(variant=variant)
            changed = {k: v.clone() for k, v in obs.items()}
            changed['aux_object_xy'].fill_(900.)
            for key in base.protocol.CRITIC_DIMS:
                changed[key].fill_(-900.)
            with torch.no_grad():
                first = actor.compute({'states': obs})
                second = actor.compute({'states': changed})
                torch.testing.assert_close(first[0], second[0], rtol=0, atol=0)
                self.assertNotEqual(first[2]['aux_loss'].item(), second[2]['aux_loss'].item())
                actor.eval()
                del changed['aux_object_xy']
                torch.testing.assert_close(actor.compute({'states': changed})[0], actor.compute({'states': obs})[0], rtol=0, atol=0)

    def test_scaler_preserves_pixels_and_label_units(self):
        obs = sample()
        space, _ = base.spaces(dims())
        scaler = optimization.VisualPositionScaler(space, device='cpu')
        raw = flatten_tensorized_space(obs)
        processed = base.models.observations(scaler(raw, train=True), space)
        for key in ('third_rgb32', 'aux_object_xy', 'aux_occlusion_gt', 'tactile_contact_ratio'):
            torch.testing.assert_close(processed[key], obs[key], rtol=0, atol=0)
        self.assertFalse(torch.allclose(processed['proprio_obs'], obs['proprio_obs']))

    def test_image_processing_initialization_and_tactile_history_match_baseline(self):
        enc = frozen_encoder()
        actor = model().eval()
        actor.initialize_visual_encoder(enc)
        rgb, touch = torch.rand(2,3,224,224), torch.rand(2,4,3,96,128)
        pixels, tactile = visual.encode_inputs(enc, rgb, touch, 'Downsample32')
        with torch.no_grad():
            expected, expected_touch = enc(rgb, touch, 'Downsample32')
            torch.testing.assert_close(actor.encode_vision(pixels.flatten(1)), expected, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(tactile, expected_touch, rtol=0, atol=0)
        self.assertFalse(tactile.requires_grad)
        self.assertTrue(all(not p.requires_grad for p in enc.parameters()))
        original = base.state.TactileHistory(2,'cpu')
        state = methods.get_method(VARIANTS[0]).observation_state(2,'cpu')
        for step in (0,0,1,2):
            result = state.update(pixels,tactile,touch,step,contact_ratios=torch.ones(2,4))
            original.update(tactile,step)
            torch.testing.assert_close(state.values, original.values, rtol=0, atol=0)
        state.reset(torch.tensor([1])); original.reset(torch.tensor([1]))
        state.update(pixels,tactile+1,touch,2,contact_ratios=torch.zeros(2,4))
        original.update(tactile+1,2)
        torch.testing.assert_close(state.values,original.values,rtol=0,atol=0)
        self.assertNotIn('third_resnet',result)

    def test_position_and_policy_losses_both_reach_cnn_with_fixed_bn(self):
        actor = model().train()
        actor.occlusion_aux_weight = 0.
        obs = sample()
        running = {k:v.clone() for k,v in actor.vision_encoder.state_dict().items() if 'running_' in k or 'num_batches' in k}
        _,_,out = actor.compute({'states':obs})
        out['aux_loss'].backward()
        self.assertGreater(actor.vision_encoder[0].weight.grad.norm().item(),0.)
        self.assertIsNotNone(actor.position_head[-1].weight.grad)
        actor.zero_grad(set_to_none=True)
        mu,_,_ = actor.compute({'states':obs})
        mu.square().mean().backward()
        self.assertGreater(actor.vision_encoder[0].weight.grad.norm().item(),0.)
        self.assertIsNone(actor.position_head[-1].weight.grad)
        for key,value in running.items():
            torch.testing.assert_close(actor.vision_encoder.state_dict()[key],value,rtol=0,atol=0)
        self.assertTrue(all(not m.training for m in actor.vision_encoder.modules() if isinstance(m,nn.BatchNorm2d)))

    def test_flattened_pixels_and_checkpointed_chunks_preserve_outputs_and_gradients(self):
        one = model().train()
        two = model().train(); two.load_state_dict(one.state_dict())
        one.visual_gradient_checkpointing = False
        two.visual_gradient_checkpointing = True
        two.visual_chunk_size = 1
        obs = sample()
        a = one.compute({'states':obs})
        b = two.compute({'states':flatten_tensorized_space(obs)})
        torch.testing.assert_close(a[0],b[0],atol=2e-5,rtol=2e-5)
        a[2]['aux_loss'].backward();b[2]['aux_loss'].backward()
        torch.testing.assert_close(one.vision_encoder[0].weight.grad,two.vision_encoder[0].weight.grad,atol=2e-5,rtol=2e-4)

    def test_real_ppo_updates_visual_weights_and_restores_trained_cnn_and_optimizer(self):
        for variant in VARIANTS:
            enc = frozen_encoder()
            obs_space, action_space = base.spaces(dims(variant))
            wrapped = SimpleNamespace(observation_space=obs_space,action_space=action_space,
                device='cpu',num_envs=2,num_agents=1,unwrapped=SimpleNamespace(encoders=enc))
            configuration = runtime.agent_configuration('VTP',variant)
            configuration['agent'].update(rollouts=2,mini_batches=1,learning_epochs=1)
            configuration['agent']['experiment'].update(write_interval=0,checkpoint_interval=0)
            agent = runtime.build_agent(wrapped,configuration,training=True,manifest={'test':True})
            self.assertIsInstance(agent,optimization.VisualPositionPPO)
            self.assertIsInstance(agent._state_preprocessor,optimization.VisualPositionScaler)
            self.assertEqual([g['lr'] for g in agent.optimizer.param_groups],[5e-4,2.5e-5])
            before = agent.policy.vision_encoder[0].weight.detach().clone()
            tactile_hash = base.artifacts.state_hash(enc.tactile.state_dict())
            agent.init(trainer_cfg={'timesteps':2});agent.set_running_mode('train')
            for step in range(2):
                states=flatten_tensorized_space(sample(variant=variant))
                with torch.no_grad():actions,_,_=agent.act(states,step,2)
                agent.record_transition(states,actions,torch.ones(2,1),states,
                    torch.zeros(2,1,dtype=torch.bool),torch.zeros(2,1,dtype=torch.bool),{},step,2)
                agent.post_interaction(step,2)
            self.assertFalse(torch.equal(before,agent.policy.vision_encoder[0].weight))
            self.assertEqual(tactile_hash,base.artifacts.state_hash(enc.tactile.state_dict()))
            self.assertGreater(len(agent.optimizer.state),0)
            agent.set_mode('eval')
            with torch.no_grad():expected=agent.policy.compute({'states':agent._state_preprocessor(states)})[0]
            with tempfile.TemporaryDirectory() as tmp:
                file=Path(tmp)/'agent.pt';agent.save(str(file))
                restored=runtime.build_agent(wrapped,configuration,training=False,manifest={'test':True})
                restored.init(trainer_cfg={'timesteps':2});restored.load(str(file));restored.set_mode('eval')
                with torch.no_grad():actual=restored.policy.compute({'states':restored._state_preprocessor(states)})[0]
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                self.assertEqual(base.artifacts.state_hash(restored.policy.vision_encoder.state_dict()),
                                 base.artifacts.state_hash(agent.policy.vision_encoder.state_dict()))
                self.assertEqual([g['lr'] for g in restored.optimizer.param_groups],[5e-4,2.5e-5])
                self.assertEqual(len(restored.optimizer.state),len(agent.optimizer.state))

    def test_run_artifacts_restore_new_methods_without_relaxing_cross_task_checks(self):
        for variant in VARIANTS:
            spec=next(s for s in base.protocol.METHOD_TASKS.values()
                      if s.policy_variant==variant and s.object_name=='Cuboid')
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);initial_predictor=root/'predictor.pt'
                torch.save({'fixture':True},initial_predictor)
                cfg=SavedConfig(task_id=spec.task_id,policy_variant=variant,modality='VTP',reward_version=4,
                    seed=42,scene=SimpleNamespace(num_envs=2),sim=SimpleNamespace(device='cpu'),
                    encoder_artifact='',occlusion_predictor=str(initial_predictor),evaluation=False)
                env=SimpleNamespace(cfg=cfg,encoders=frozen_encoder(),scene_hash='scene',
                                    scene_identity={},perception_execution={})
                run=root/'run';run.mkdir()
                manifest=runtime.save_run(env,runtime.agent_configuration('VTP',variant),run,['test'],2)
                self.assertEqual(manifest['visual_encoder']['trained_storage'],'checkpoint.policy.vision_encoder')
                self.assertTrue(manifest['visual_encoder']['frozen_tactile_cnn'])
                checkpoint=run/'checkpoints/agent_2.pt';checkpoint.parent.mkdir()
                digest=torch.tensor(list(bytes.fromhex(base.artifacts.json_hash(manifest))),dtype=torch.uint8)
                torch.save({'paper_manifest':{'digest':digest}},checkpoint)
                restored,_,loaded=runtime.restored_cfg(spec.task_id,checkpoint,evaluation=True)
                self.assertEqual(restored.encoder_artifact,str(run/'params/encoders.pt'))
                self.assertTrue(restored.evaluation)
                self.assertEqual(loaded,manifest)
                other=next(s for s in base.protocol.METHOD_TASKS.values()
                           if s.policy_variant in VARIANTS and s.policy_variant!=variant and s.object_name=='Cuboid')
                with self.assertRaisesRegex(ValueError,'task/version'):
                    base.artifacts.load_run(checkpoint,other.task_id)
                with (run/'params/encoders.pt').open('ab') as f:f.write(b'tampered')
                with self.assertRaisesRegex(ValueError,'artifact hash mismatch'):
                    base.artifacts.load_run(checkpoint,spec.task_id)

    def test_source_migration_is_exact_and_dashboard_discovers_all_six_tasks(self):
        compatibility=base.bootstrap.offline_module('compatibility')
        current=base.artifacts.code_identity()['files']
        self.assertTrue(compatibility.equivalent_p_optimization(compatibility.BEFORE_VISUAL_POSITION_AUX,current))
        changed=dict(current)
        changed['source/tacex_tasks/tacex_tasks/paper_grasping/control.py']='unregistered-action-change'
        self.assertFalse(compatibility.equivalent_p_optimization(compatibility.BEFORE_VISUAL_POSITION_AUX,changed))
        sys.path.insert(0,str(base.REPO))
        from training_dashboard.catalog import Catalog
        catalog=Catalog(base.REPO)
        options=[o for o in catalog.task_options if o['method'] in VARIANTS]
        self.assertEqual(len(options),6)
        self.assertTrue(all(o['needs_predictor'] for o in options))


if __name__ == '__main__':
    unittest.main()
