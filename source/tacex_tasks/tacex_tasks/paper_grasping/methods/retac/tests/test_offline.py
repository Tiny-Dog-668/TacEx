"""Small CPU contract checks; no Isaac imports or GPU execution."""

from copy import deepcopy
from pathlib import Path
import pickle
import sys
import tempfile
import types
import unittest
from unittest.mock import patch, Mock

import torch

REPO = next(p for p in Path(__file__).resolve().parents if (p / 'scripts/paper_grasping/_bootstrap.py').is_file())
sys.path.insert(0, str(REPO / 'source/tacex_tasks/test'))
import test_paper_grasping_offline as base

runtime = base.bootstrap.offline_module('runtime')
methods = base.bootstrap.offline_module('methods')
config = methods.get_method('retac')
state = base.bootstrap.offline_module('methods.retac.observations')
DIMS = base.protocol.observation_dims('VTP', 4, 'retac')
TASK = 'TacEx-Paper-ReTac-Downsample32-Drawer-Occlusion-Cuboid-v3'


def actor():
    return base.models.make_actor(*base.spaces(DIMS), 'cpu',
                                 runtime.agent_configuration('VTP', 'retac')['models']['policy'])


class ReTacTests(unittest.TestCase):
    def test_task_contract_registration_pickle_and_training(self):
        specs = [s for s in base.protocol.METHOD_TASKS.values() if s.policy_variant == 'retac']
        self.assertEqual(len(specs), 6)
        self.assertEqual((len(base.protocol.METHOD_TASKS), len(base.protocol.ALL_TASKS)), (87, 159))
        self.assertEqual(sum(DIMS.values()), 13616)
        self.assertEqual(set(specs[0].actor_keys), set(DIMS) - set(base.protocol.CRITIC_DIMS))
        self.assertFalse(methods.requires_occlusion_predictor(types.SimpleNamespace(modality='VTP', policy_variant='retac')))
        self.assertFalse(config.SUPPORTS_ALPHA_RECORDING)
        settings = runtime.agent_configuration('VTP', 'retac')
        self.assertEqual(settings['agent'], runtime.agent_configuration('VTP', 'vtp_concat')['agent'])
        self.assertEqual(settings['trainer']['timesteps'], 200000)
        self.assertEqual(type(actor()).__name__, config.ACTOR_CLASS_NAME)
        captured = {}
        stubs = {'gymnasium': types.SimpleNamespace(register=lambda **kw: captured.update({kw['id']: kw})),
                 'isaaclab.utils': types.SimpleNamespace(configclass=lambda cls: cls),
                 'paper_grasping_offline.scene': types.SimpleNamespace(PaperGraspCfg=type('Cfg', (), {}))}
        with patch.dict(sys.modules, stubs):
            for spec in specs:
                config.register_task(spec)
                self.assertEqual(base.protocol.episode_steps(spec.reward_version), 150)
                self.assertEqual(len(base.protocol.evaluation_grid(spec.reward_version)), 1300)
                self.assertEqual(base.protocol.training_bounds(spec.reward_version), (.515, .640, -.1192, .1326))
            self.assertEqual(len(captured), 6)
            for task, entry in captured.items():
                cfg = pickle.loads(pickle.dumps(entry['kwargs']['env_cfg_entry_point']()))
                self.assertEqual(cfg.task_id, task)
                self.assertEqual(cfg.policy_variant, 'retac')
                self.assertEqual(cfg.retac_fusion_equation, config.FUSION_EQUATION)
                self.assertIn('no_ACT_CVAE_TacRecon_InfoNCE', cfg.retac_adaptation)

    def test_equations_bidirectional_attention_and_endpoints(self):
        f = actor().fusion
        v, t, p = torch.randn(2, 49, 512), torch.randn(2, 4, 512), torch.randn(2, 18)
        actual_v, actual_t, extra = f(v, t, p, True)
        ve = f.visual_norm(v + f.visual_to_touch(v, t, t, need_weights=False)[0])
        te = f.touch_norm(t + f.touch_to_visual(t, v, v, need_weights=False)[0])
        alpha = torch.sigmoid(f.state_gate(p) / f.tau_g.clamp_min(.1))[:, None, :]
        torch.testing.assert_close(actual_v, (1-alpha)*v + alpha*ve)
        torch.testing.assert_close(actual_t, alpha*t + (1-alpha)*te)
        for name, shape in [('retac_visual_to_touch_attention', (2, 8, 49, 4)),
                            ('retac_touch_to_visual_attention', (2, 8, 4, 49))]:
            self.assertEqual(extra[name].shape, shape)
            torch.testing.assert_close(extra[name].sum(-1), torch.ones(shape[:-1]))
        for a, expected_v, expected_t in [(0., v, te), (1., ve, t)]:
            result = f.reciprocal(v, t, ve, te, torch.full((2, 1), a))
            torch.testing.assert_close(result[0], expected_v, rtol=0, atol=0)
            torch.testing.assert_close(result[1], expected_t, rtol=0, atol=0)

    def test_gate_only_reads_proprio_and_temperature_floor(self):
        a = actor()
        obs = base.sample_obs(2, DIMS)
        expected = a.compute({'states': obs})[2]['retac_alpha_values']
        changed = {k: torch.randn_like(v)*100 for k,v in obs.items()}
        changed['proprio_obs'] = obs['proprio_obs']
        torch.testing.assert_close(a.compute({'states': changed})[2]['retac_alpha_values'], expected, rtol=0, atol=0)
        self.assertEqual(float(a.fusion.tau_g), 1.)
        with torch.no_grad():
            a.fusion.tau_g.fill_(-1.)
        torch.testing.assert_close(a.fusion.gate(obs['proprio_obs']), torch.sigmoid(a.fusion.state_gate(obs['proprio_obs'])/.1))
        a.fusion.gate(obs['proprio_obs']).sum().backward()
        self.assertEqual(float(a.fusion.tau_g.grad), 0.)

    def test_actor_whitelist_both_modalities_and_gradients(self):
        a = actor()
        obs = {k:v.requires_grad_() for k,v in base.sample_obs(2, DIMS).items()}
        mean, log_std, extra = a.compute({'states': obs})
        self.assertEqual(mean.shape, (2, 5)); self.assertEqual(log_std.shape, (5,))
        self.assertNotIn('aux_loss', extra)
        deployable = {k:obs[k] for k in base.protocol.ALL_TASKS[TASK].actor_keys}
        deployable.update(aux_occlusion_gt=torch.full((2,1), float('nan')), tactile_contact_ratio=torch.zeros(2,4))
        torch.testing.assert_close(a.compute({'states': deployable})[0], mean, rtol=0, atol=0)
        mean.square().sum().backward()
        for key in base.protocol.ALL_TASKS[TASK].actor_keys:
            self.assertGreater(float(obs[key].grad.abs().sum()), 0.)
        for key in base.protocol.CRITIC_DIMS:
            self.assertIsNone(obs[key].grad)
        for module in [a.fusion.visual_to_touch, a.fusion.touch_to_visual, a.fusion.state_gate]:
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None), 0.)
        self.assertGreater(float(a.fusion.tau_g.grad.abs()), 0.)
        for attn in [a.fusion.visual_to_touch, a.fusion.touch_to_visual]:
            for grad in attn.in_proj_weight.grad.chunk(3):
                self.assertGreater(float(grad.abs().sum()), 0.)
        for key in [config.VISION_KEY, *base.protocol.TACTILE_KEYS, 'proprio_obs']:
            changed = dict(obs); changed[key] = torch.randn_like(obs[key])*10
            self.assertFalse(torch.allclose(a.compute({'states': changed})[0], mean))

    def test_current_frame_cache_repeat_partial_reset_and_encoder_dispatch(self):
        cache = state.ReTacObservations(2, 'cpu')
        v, t = torch.zeros(2,49,256), torch.zeros(2,4,256)
        first = cache.update(v,t,None,7)
        repeat = cache.update(v+99,t+99,None,7)
        for key in first:
            torch.testing.assert_close(first[key], repeat[key], rtol=0, atol=0)
        cache.reset([0]); partial = cache.update(v+2,t+2,None,7)
        self.assertEqual(partial[config.VISION_KEY][:,0].tolist(), [2.,0.])
        for key in base.protocol.TACTILE_KEYS:
            self.assertEqual(partial[key][:,0].tolist(), [2.,0.])
        next_frame = cache.update(v+3,t+3,None,8)
        self.assertTrue((next_frame[config.VISION_KEY] == 3).all())
        self.assertFalse(first[config.VISION_KEY].any())
        with self.assertRaises(ValueError): cache.update(torch.zeros(2,256),t,None,9)
        encoder = Mock(); encoder.forward_spatial.return_value = (v,t)
        config.encode_features(encoder, 'rgb', 'touch', 'Downsample32')
        encoder.forward_spatial.assert_called_once_with('rgb', 'touch', 'Downsample32')

    def test_actual_environment_spatial_observation_path(self):
        env = object.__new__(base.environment_class_without_isaac()); n=2
        env.device,env.num_envs,env.common_step_counter = 'cpu',n,0
        env.cfg = types.SimpleNamespace(modality='VTP',reward_version=4,policy_variant='retac',
            vision_profile='Full',observation_space=DIMS)
        env.history = state.ReTacObservations(n,'cpu')
        env.encoders = Mock(); env.encoders.forward_spatial.return_value = (torch.ones(n,49,256),torch.ones(n,4,256))
        env._touch = Mock(return_value=(torch.zeros(n,4,3,2,2),torch.zeros(n,4)))
        env.third_person_camera = types.SimpleNamespace(data=types.SimpleNamespace(output={'rgb':torch.zeros(n,2,2,3)}))
        env._rgb = lambda raw,h,w: torch.zeros(n,3,h,w)
        env._feature_step,env._features = -1,None; env._previous_tcp = None
        env._previous_tcp_valid = torch.zeros(n,dtype=torch.bool); env._tcp_world = lambda:torch.zeros(n,3)
        env._body_idx=0; env.predictor=None
        env._robot = types.SimpleNamespace(data=types.SimpleNamespace(joint_pos=torch.rand(n,9),joint_vel=torch.rand(n,9),
            body_link_pos_w=torch.rand(n,9,3),body_link_quat_w=torch.rand(n,9,4),
            body_link_lin_vel_w=torch.rand(n,9,3),body_link_ang_vel_w=torch.rand(n,9,3)))
        env._can = types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=torch.rand(n,3),root_quat_w=torch.rand(n,4),
            root_lin_vel_w=torch.rand(n,3),root_ang_vel_w=torch.rand(n,3)))
        env.scene = types.SimpleNamespace(env_origins=torch.zeros(n,3))
        first = env._get_observations()['policy']; second = env._get_observations()['policy']
        self.assertEqual(env.encoders.forward_spatial.call_count,1); self.assertEqual(env._touch.call_count,1)
        self.assertEqual(set(first), set(DIMS))
        for key, dim in DIMS.items():
            self.assertEqual(first[key].shape, (n,dim)); torch.testing.assert_close(first[key],second[key])

    def test_real_ppo_update_and_save_restore(self):
        from skrl.utils.spaces.torch import flatten_tensorized_space
        obs_space, action_space = base.spaces(DIMS)
        wrapped = types.SimpleNamespace(observation_space=obs_space, action_space=action_space, device='cpu', num_envs=2)
        cfg = runtime.agent_configuration('VTP', 'retac')
        cfg['agent'].update(rollouts=4, learning_epochs=1, mini_batches=2)
        cfg['agent']['experiment'].update(write_interval=0, checkpoint_interval=0)
        manifest = {'spec':base.protocol.ALL_TASKS[TASK].to_dict()}
        agent = runtime.build_agent(wrapped,cfg,training=True,manifest=manifest)
        agent.init(trainer_cfg={'timesteps':4}); agent.set_running_mode('train')
        before = agent.policy.fusion.visual_to_touch.in_proj_weight.detach().clone()
        for step in range(4):
            obs = flatten_tensorized_space(base.sample_obs(2,DIMS))
            with torch.no_grad(): actions,_,_ = agent.act(obs,step,4)
            agent.record_transition(obs,actions,torch.ones(2,1),obs,torch.zeros(2,1,dtype=torch.bool),
                                    torch.zeros(2,1,dtype=torch.bool),{},step,4)
            agent.post_interaction(step,4)
        self.assertFalse(torch.equal(before,agent.policy.fusion.visual_to_touch.in_proj_weight))
        self.assertIn('Policy / retac_alpha', agent.tracking_data)
        self.assertIn('Policy / retac_temperature', agent.tracking_data)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'agent.pt'; agent.save(str(path))
            restored = runtime.build_agent(wrapped,cfg,training=False,manifest=manifest)
            restored.init(trainer_cfg={'timesteps':4}); restored.load(str(path))
            with torch.no_grad():
                expected = agent.policy.compute({'states':agent._state_preprocessor(obs,train=False)})[0]
                actual = restored.policy.compute({'states':restored._state_preprocessor(obs,train=False)})[0]
            torch.testing.assert_close(expected,actual,rtol=0,atol=0)
        self.assertEqual(int(agent.paper_identity.completed_steps),4)

    def test_cross_method_checkpoints_and_invalid_configuration_rejected(self):
        # Check rejection before any source/payload load can reinterpret another method.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'checkpoints').mkdir(); (root/'params').mkdir()
            checkpoint = root/'checkpoints/agent_1.pt'; checkpoint.touch()
            manifest = {'task_id': 'TacEx-Paper-VTT-Downsample32-Drawer-Occlusion-Cuboid-v3', 'version':4}
            base.artifacts.write_json(root/'params/manifest.json', manifest)
            with self.assertRaisesRegex(ValueError, 'task/version mismatch'):
                base.artifacts.load_run(checkpoint, TASK)
            manifest.update(task_id=TASK, spec={'policy_variant':'vtt'})
            base.artifacts.write_json(root/'params/manifest.json', manifest)
            with self.assertRaisesRegex(ValueError, 'method mismatch'):
                base.artifacts.load_run(checkpoint, TASK)
        settings = runtime.agent_configuration('VTP','retac')['models']['policy']
        settings['num_heads'] = 4
        with self.assertRaisesRegex(ValueError, 'architecture'):
            base.models.make_actor(*base.spaces(DIMS), 'cpu', settings)

    def test_exact_source_migration_rejects_unknown_drift(self):
        compatibility = base.bootstrap.offline_module('compatibility')
        current = base.artifacts.code_identity()['files']
        for prior in [compatibility.BEFORE_RETAC, compatibility.BEFORE_VISUOTACTILE_NO_GATE,
                      compatibility.BEFORE_VTP_CONCAT]:
            with self.assertWarns(UserWarning): base.artifacts.verify_code({'files':prior})
        unknown = deepcopy(current); unknown['source/tacex_tasks/tacex_tasks/paper_grasping/methods/retac/fusion.py'] = 'unknown'
        with self.assertRaises(ValueError): base.artifacts.verify_code({'files':unknown})
        self.assertFalse(any('/tests/' in p for p in current))


if __name__ == '__main__':
    unittest.main(verbosity=2)
