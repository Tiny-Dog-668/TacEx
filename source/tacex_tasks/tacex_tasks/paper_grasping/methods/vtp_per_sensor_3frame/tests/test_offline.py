"""Small CPU contracts for independent tactile history compression; no Isaac/GPU."""

import ast
from copy import deepcopy
from pathlib import Path
import pickle
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import torch

REPO = next(p for p in Path(__file__).resolve().parents if (p / 'scripts/paper_grasping/_bootstrap.py').is_file())
sys.path.insert(0, str(REPO / 'source/tacex_tasks/test'))
import test_paper_grasping_offline as base

runtime = base.bootstrap.offline_module('runtime')
methods = base.bootstrap.offline_module('methods')
config = methods.get_method('vtp_per_sensor_3frame')
TASK = 'TacEx-Paper-VTPPerSensor3Frame-Downsample32-Drawer-Occlusion-Cuboid-v3'
DIMS = base.protocol.observation_dims('VTP', 4, config.POLICY_VARIANT)


def actor():
    return base.models.make_actor(*base.spaces(DIMS), 'cpu',
                                 runtime.agent_configuration('VTP', config.POLICY_VARIANT)['models']['policy'])


class OfflineConfig(types.SimpleNamespace):
    def to_dict(self):
        return vars(self)


class EncoderStub:
    def save(self, path):
        torch.save({'test': torch.ones(1)}, path)


class PerSensorTests(unittest.TestCase):
    def test_task_dimensions_common_config_and_visual_initialization(self):
        specs = [s for s in base.protocol.METHOD_TASKS.values() if s.policy_variant == config.POLICY_VARIANT]
        self.assertEqual({s.object_name for s in specs}, {'Cube', 'Cuboid', 'Cylinder'})
        self.assertIn(TASK, [s.task_id for s in specs])
        self.assertEqual((len(base.protocol.CURRENT_TASKS), len(base.protocol.ALL_TASKS)), (105, 159))
        self.assertEqual(DIMS, base.protocol.observation_dims('VTP', 4, 'visuotactile_rl_nogate'))
        self.assertEqual(sum(DIMS.values()), 3889)
        self.assertEqual(base.protocol.episode_steps(4), 150)
        self.assertEqual(len(base.protocol.evaluation_grid(4)), 1300)
        self.assertFalse(methods.requires_occlusion_predictor(types.SimpleNamespace(modality='VTP', policy_variant=config.POLICY_VARIANT)))
        original = runtime.agent_configuration('VTP', 'visuotactile_rl_nogate')
        settings = runtime.agent_configuration('VTP', config.POLICY_VARIANT)
        self.assertEqual(settings['agent'], original['agent'])
        self.assertEqual(settings['models']['value'], original['models']['value'])
        self.assertEqual(settings['trainer'], original['trainer'])
        with torch.random.fork_rng():
            torch.manual_seed(42); a = actor()
            torch.manual_seed(42)
            old = base.models.make_actor(*base.spaces(DIMS), 'cpu', original['models']['policy'])
        for k,v in a.vision_proj.state_dict().items():
            torch.testing.assert_close(v, old.vision_proj.state_dict()[k], rtol=0, atol=0)
        self.assertEqual(a.mlp[0].in_features, 1298)
        self.assertEqual(sum(p.numel() for p in a.parameters()), 1366026)
        for bad_spec in [base.protocol.TaskSpec('Unknown','VTP','Downsample32',4,config.POLICY_VARIANT),
                         base.protocol.TaskSpec('Cuboid','VTP','Full',4,config.POLICY_VARIANT)]:
            with self.assertRaises(ValueError): config.task_id(bad_spec)

    def test_registration_pickle_and_scene_protocol_parity(self):
        captured = {}
        stubs = {'gymnasium': types.SimpleNamespace(register=lambda **kw: captured.update({kw['id']:kw})),
                 'isaaclab.utils': types.SimpleNamespace(configclass=lambda cls:cls),
                 'paper_grasping_offline.scene': types.SimpleNamespace(PaperGraspCfg=type('Cfg',(),{}))}
        with patch.dict(sys.modules, stubs):
            config.register_task(base.protocol.ALL_TASKS[TASK])
            entry = captured[TASK]; cfg = pickle.loads(pickle.dumps(entry['kwargs']['env_cfg_entry_point']()))
            self.assertEqual(cfg.task_id, TASK)
            self.assertEqual(cfg.visuotactile_history_frames, 3)
            self.assertFalse(cfg.visuotactile_contact_gate_enabled)
            self.assertFalse(cfg.vtp_per_sensor_shared_weights)
            self.assertEqual(cfg.vtp_per_sensor_input_order, config.INPUT_ORDER)
        class Replaceable(types.SimpleNamespace):
            def replace(self, **values): return type(self)(**{**vars(self),**values})
        class Base:
            def __post_init__(self): pass
        tree = ast.parse((base.PACKAGE/'scene.py').read_text())
        cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PaperGraspCfg')
        post = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__post_init__')
        module = ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name='Cfg',bases=[ast.Name(id='Base',ctx=ast.Load())],
            keywords=[],body=[post],decorator_list=[])],type_ignores=[]))
        ns = dict(Base=Base,OBJECTS=base.protocol.OBJECTS,observation_dims=base.protocol.observation_dims,
            training_bounds=base.protocol.training_bounds,episode_steps=base.protocol.episode_steps,
            settled_center_height=base.protocol.settled_center_height,CAN_RANDOM_CENTER_X=.58,CAN_RANDOM_CENTER_Y=0.,
            sim_utils=types.SimpleNamespace(CuboidCfg=Replaceable,CylinderCfg=Replaceable,PreviewSurfaceCfg=Replaceable))
        exec(compile(module,'actual_scene_post_init','exec'),ns)
        configs = []
        for variant in ['visuotactile_rl_nogate',config.POLICY_VARIANT]:
            c = ns['Cfg'](); c.object_name,c.modality,c.reward_version = 'Cuboid','VTP',4
            c.policy_variant,c.vision_profile,c.evaluation = variant,'Downsample32',False
            c.sim,c.decimation = Replaceable(dt=1/60),1
            c.can = Replaceable(spawn=Replaceable(rigid_props={'mass':.1},collision_props=Replaceable(rest_offset=.0005)),
                                init_state=Replaceable(pos=(0.,0.,0.)))
            c.box_floor = Replaceable(init_state=Replaceable(pos=(.66,0.,.0144)),spawn=Replaceable(
                size=(.45,.522,.0288),collision_props=Replaceable(rest_offset=.0005)))
            c.success_lift_delta = .035; c.__post_init__()
            configs.append({k:v for k,v in vars(c).items() if k!='policy_variant'})
        self.assertEqual(configs[0], configs[1])

    def test_sensor_independence_concat_order_and_all_frame_gradients(self):
        a = actor(); obs = {k:v.requires_grad_() for k,v in base.sample_obs(2,DIMS).items()}
        with patch.object(a.mlp[0], 'forward', wraps=a.mlp[0].forward) as first:
            mean,_,extra = a.compute({'states':obs})
        fused = first.call_args.args[0]
        expected = torch.cat([a.vision_proj(obs[config.VISION_KEY]),
            *[a.tactile_projections[k](obs[k]) for k in base.protocol.TACTILE_KEYS],obs['proprio_obs']],-1)
        torch.testing.assert_close(fused,expected,rtol=0,atol=0)
        self.assertEqual(extra,{})
        self.assertEqual(len({a.tactile_projections[k][1].weight.data_ptr() for k in base.protocol.TACTILE_KEYS}),4)
        # Each tactile block must depend only on its own sensor, all three frames.
        for i,key in enumerate(base.protocol.TACTILE_KEYS):
            grads = torch.autograd.grad(fused[:,(i+1)*256:(i+2)*256].square().sum(),
                [obs[k] for k in base.protocol.TACTILE_KEYS],retain_graph=True,allow_unused=True)
            for j,grad in enumerate(grads):
                if i==j:
                    self.assertTrue((grad.reshape(2,3,256).abs().sum((0,2))>0).all())
                else:
                    self.assertTrue(grad is None or not grad.any())
        mean.square().sum().backward()
        for key in base.protocol.ALL_TASKS[TASK].actor_keys:
            self.assertGreater(float(obs[key].grad.abs().sum()),0.)
        for key in [config.GATE_KEY,*base.protocol.CRITIC_DIMS]: self.assertIsNone(obs[key].grad)
        self.assertTrue((obs[config.VISION_KEY].grad.reshape(2,3,256).abs().sum((0,2))>0).all())
        for key in base.protocol.TACTILE_KEYS:
            self.assertGreater(float(a.tactile_projections[key][1].weight.grad.abs().sum()),0.)

    def test_contact_and_privileged_whitelist_and_invalid_shapes(self):
        a = actor(); obs = base.sample_obs(2,DIMS); expected=a.compute({'states':obs})[0]
        changed={k:obs[k] for k in base.protocol.ALL_TASKS[TASK].actor_keys}
        changed.update(tactile_gate=torch.full((2,1),float('nan')),aux_occlusion_gt=torch.rand(2,1))
        torch.testing.assert_close(a.compute({'states':changed})[0],expected,rtol=0,atol=0)
        settings=runtime.agent_configuration('VTP',config.POLICY_VARIANT)['models']['policy']
        settings['tactile_time_window']=10
        with self.assertRaises(ValueError):base.models.make_actor(*base.spaces(DIMS),'cpu',settings)
        bad_dims=dict(DIMS);bad_dims[base.protocol.TACTILE_KEYS[0]]=256
        with self.assertRaises(ValueError):base.models.make_actor(*base.spaces(bad_dims),'cpu',
            runtime.agent_configuration('VTP',config.POLICY_VARIANT)['models']['policy'])

    def test_shared_three_frame_cache_repeat_partial_reset_and_no_cross_episode_history(self):
        cache=config.observation_state(2,'cpu')
        v,t=torch.zeros(2,256),torch.zeros(2,4,256)
        depth=dict(depth_mm=torch.full((2,4,2,2),28.5),surface_mm=[28.5]*4,gel_mm=[4.5]*4)
        cache.update(v,t,None,0,**depth)
        cache.update(v+1,t+1,None,1,**depth)
        first=cache.update(v+2,t+2,None,2,**depth)
        for key in [config.VISION_KEY,*base.protocol.TACTILE_KEYS]:
            self.assertEqual(first[key][0].reshape(3,256)[:,0].tolist(),[0.,1.,2.])
        duplicate=cache.update(v+99,t+99,None,2,**depth)
        for key in first:torch.testing.assert_close(first[key],duplicate[key],rtol=0,atol=0)
        cache.reset([0]);partial=cache.update(v+77,t+77,None,2,**depth)
        for key in [config.VISION_KEY,*base.protocol.TACTILE_KEYS]:
            self.assertEqual(partial[key][0].reshape(3,256)[:,0].tolist(),[77.,77.,77.])
            self.assertEqual(partial[key][1].reshape(3,256)[:,0].tolist(),[0.,1.,2.])
        newer=cache.update(v+3,t+3,None,3,**depth)
        self.assertEqual(newer[config.VISION_KEY][0].reshape(3,256)[:,0].tolist(),[77.,77.,3.])
        self.assertEqual(newer[config.VISION_KEY][1].reshape(3,256)[:,0].tolist(),[1.,2.,3.])
        self.assertEqual(first[config.VISION_KEY][0].reshape(3,256)[:,0].tolist(),[0.,1.,2.])

    def test_actual_environment_observation_dispatch(self):
        env=object.__new__(base.environment_class_without_isaac());n=2
        env.device,env.num_envs,env.common_step_counter='cpu',n,0
        env.cfg=types.SimpleNamespace(modality='VTP',reward_version=4,policy_variant=config.POLICY_VARIANT,
            vision_profile='Downsample32',observation_space=DIMS,visuotactile_indentation_threshold_mm=.05,
            visuotactile_contact_area_threshold=.01)
        env.history=config.observation_state(n,'cpu')
        env.encoders=Mock(return_value=(torch.ones(n,256),torch.ones(n,4,256)))
        env._touch=Mock(return_value=(torch.zeros(n,4,3,2,2),torch.zeros(n,4)))
        for name in base.protocol.SENSORS:
            setattr(env,'gsmini_'+name,types.SimpleNamespace(data=types.SimpleNamespace(output={'height_map':torch.full((n,2,2),28.5)}),
                cfg=types.SimpleNamespace(sensor_camera_cfg=types.SimpleNamespace(resolution=(2,2)),
                    optical_sim_cfg=types.SimpleNamespace(gelpad_height=.0045,gelpad_to_camera_min_distance=.024))))
        env.third_person_camera=types.SimpleNamespace(data=types.SimpleNamespace(output={'rgb':torch.zeros(n,2,2,3)}))
        env._rgb=lambda raw,h,w:torch.zeros(n,3,h,w)
        env._feature_step,env._features=-1,None;env._previous_tcp=None
        env._previous_tcp_valid=torch.zeros(n,dtype=torch.bool);env._tcp_world=lambda:torch.zeros(n,3)
        env._body_idx=0;env.predictor=None
        env._robot=types.SimpleNamespace(data=types.SimpleNamespace(joint_pos=torch.rand(n,9),joint_vel=torch.rand(n,9),
            body_link_pos_w=torch.rand(n,9,3),body_link_quat_w=torch.rand(n,9,4),
            body_link_lin_vel_w=torch.rand(n,9,3),body_link_ang_vel_w=torch.rand(n,9,3)))
        env._can=types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=torch.rand(n,3),root_quat_w=torch.rand(n,4),
            root_lin_vel_w=torch.rand(n,3),root_ang_vel_w=torch.rand(n,3)))
        env.scene=types.SimpleNamespace(env_origins=torch.zeros(n,3))
        first=env._get_observations()['policy'];second=env._get_observations()['policy']
        self.assertEqual(env.encoders.call_count,1);self.assertEqual(env._touch.call_count,1)
        self.assertEqual(set(first),set(DIMS))
        for key,dim in DIMS.items():
            self.assertEqual(first[key].shape,(n,dim));torch.testing.assert_close(first[key],second[key])
        config.validate_observations(env,first)

    def test_real_ppo_update_and_exact_restore(self):
        from skrl.utils.spaces.torch import flatten_tensorized_space
        obs_space,action_space=base.spaces(DIMS)
        wrapped=types.SimpleNamespace(observation_space=obs_space,action_space=action_space,device='cpu',num_envs=2)
        settings=runtime.agent_configuration('VTP',config.POLICY_VARIANT)
        settings['agent'].update(rollouts=4,learning_epochs=1,mini_batches=2)
        settings['agent']['experiment'].update(write_interval=0,checkpoint_interval=0)
        manifest={'spec':base.protocol.ALL_TASKS[TASK].to_dict()}
        agent=runtime.build_agent(wrapped,settings,training=True,manifest=manifest)
        agent.init(trainer_cfg={'timesteps':4});agent.set_running_mode('train')
        before={k:agent.policy.tactile_projections[k][1].weight.detach().clone() for k in base.protocol.TACTILE_KEYS}
        for step in range(4):
            obs=flatten_tensorized_space(base.sample_obs(2,DIMS))
            with torch.no_grad():actions,_,_=agent.act(obs,step,4)
            agent.record_transition(obs,actions,torch.ones(2,1),obs,torch.zeros(2,1,dtype=torch.bool),
                torch.zeros(2,1,dtype=torch.bool),{},step,4)
            agent.post_interaction(step,4)
        for k in base.protocol.TACTILE_KEYS:
            self.assertFalse(torch.equal(before[k],agent.policy.tactile_projections[k][1].weight))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'agent.pt';agent.save(str(path))
            restored=runtime.build_agent(wrapped,settings,training=False,manifest=manifest)
            restored.init(trainer_cfg={'timesteps':4});restored.load(str(path))
            with torch.no_grad():
                expected=agent.policy.compute({'states':agent._state_preprocessor(obs,train=False)})[0]
                actual=restored.policy.compute({'states':restored._state_preprocessor(obs,train=False)})[0]
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        self.assertEqual(int(agent.paper_identity.completed_steps),4)

    def test_artifact_roundtrip_cross_method_rejection_and_precise_source_migration(self):
        cfg=OfflineConfig(task_id=TASK,modality='VTP',policy_variant=config.POLICY_VARIANT,reward_version=4,
            object_name='Cuboid',seed=42,scene=types.SimpleNamespace(num_envs=2),occlusion_predictor='',encoder_artifact='',
            robot_joint_pos_noise=.03,robot_joint_vel_noise=.1,action_noise_scale=.01)
        env=types.SimpleNamespace(cfg=cfg,encoders=EncoderStub(),scene_hash='scene',scene_identity={},perception_execution={})
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);manifest=runtime.save_run(env,runtime.agent_configuration('VTP',config.POLICY_VARIANT),run,['test'],200000)
            self.assertNotIn('params/occlusion_predictor.pt',manifest['files'])
            (run/'checkpoints').mkdir();checkpoint=run/'checkpoints/agent_200000.pt'
            digest=torch.tensor(list(bytes.fromhex(base.artifacts.json_hash(manifest))),dtype=torch.uint8)
            torch.save({'paper_manifest':{'digest':digest}},checkpoint)
            restored,_,_=runtime.restored_cfg(TASK,checkpoint,evaluation=True,num_envs=2)
            self.assertEqual(restored.policy_variant,config.POLICY_VARIANT)
            self.assertEqual(restored.occlusion_predictor,'')
            for wrong in ['TacEx-Paper-VisuotactileRL-NoGate-Downsample32-Drawer-Occlusion-Cuboid-v3',
                          'TacEx-Paper-VTPConcat-Downsample32-Drawer-Occlusion-Cuboid-v3']:
                with self.assertRaises(ValueError):base.artifacts.load_run(checkpoint,wrong)
            broken=deepcopy(manifest);broken['spec']['policy_variant']='visuotactile_rl_nogate'
            base.artifacts.write_json(run/'params/manifest.json',broken)
            with self.assertRaisesRegex(ValueError,'method mismatch'):base.artifacts.load_run(checkpoint,TASK)
        compatibility=base.bootstrap.offline_module('compatibility')
        for prior in [compatibility.BEFORE_PER_SENSOR_3FRAME,compatibility.BEFORE_RETAC,compatibility.BEFORE_VTP_CONCAT]:
            with self.assertWarns(UserWarning):base.artifacts.verify_code({'files':prior})
        unknown=base.artifacts.code_identity()['files'];unknown['source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_per_sensor_3frame/actor.py']='unknown'
        with self.assertRaises(ValueError):base.artifacts.verify_code({'files':unknown})


if __name__=='__main__':
    unittest.main(verbosity=2)
