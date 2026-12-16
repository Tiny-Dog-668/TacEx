"""Fast CPU contracts for grouped tactile self-attention; no Isaac/GPU execution."""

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

REPO = next(p for p in Path(__file__).resolve().parents if (p/'scripts/paper_grasping/_bootstrap.py').is_file())
sys.path.insert(0, str(REPO/'source/tacex_tasks/test'))
import test_paper_grasping_offline as base

runtime = base.bootstrap.offline_module('runtime')
methods = base.bootstrap.offline_module('methods')
config = methods.get_method('grouped_tactile_gate')
TASK = 'TacEx-Paper-GroupedTactileGate-Downsample32-Drawer-Occlusion-Cuboid-v3'
DIMS = base.protocol.observation_dims('VTP', 4, config.POLICY_VARIANT)
KEYS = base.protocol.TACTILE_KEYS


def actor():
    return base.models.make_actor(*base.spaces(DIMS), 'cpu',
        runtime.agent_configuration('VTP', config.POLICY_VARIANT)['models']['policy'])


def sample(n=3):
    obs = base.sample_obs(n, DIMS)
    obs[config.CONTACT_KEY].fill_(.02)
    obs[config.LABEL_KEY].fill_(.25)
    return obs


def depth(n=2):
    return dict(depth_mm=torch.full((n,4,10,10),28.5),surface_mm=[28.5]*4,gel_mm=[4.5]*4)


class OfflineConfig(types.SimpleNamespace):
    def to_dict(self): return vars(self)


class EncoderStub:
    def save(self, path): torch.save({'test':torch.ones(1)},path)


class GroupedTests(unittest.TestCase):
    def test_task_contract_factory_and_shared_ppo(self):
        specs = [s for s in base.protocol.METHOD_TASKS.values() if s.policy_variant==config.POLICY_VARIANT]
        self.assertEqual({s.object_name for s in specs},set(base.protocol.OBJECTS))
        self.assertIn(TASK,[s.task_id for s in specs])
        self.assertEqual((len(base.protocol.CURRENT_TASKS),len(base.protocol.ALL_TASKS)),(105,159))
        self.assertEqual(sum(DIMS.values()),1333)
        self.assertEqual(sum(DIMS[k] for k in specs[0].actor_keys),1302)
        self.assertEqual(base.protocol.episode_steps(4),150)
        self.assertEqual(len(base.protocol.evaluation_grid(4)),1300)
        self.assertTrue(methods.requires_occlusion_predictor(types.SimpleNamespace(modality='VTP',policy_variant=config.POLICY_VARIANT)))
        self.assertFalse(config.SUPPORTS_ALPHA_RECORDING)
        current=runtime.agent_configuration('VTP',config.POLICY_VARIANT)
        baseline=runtime.agent_configuration('VTP','vtp_concat')
        old=deepcopy(current['agent']);old.pop('aux_enable')
        expected=deepcopy(baseline['agent']);expected.pop('aux_enable')
        self.assertEqual(old,expected)
        self.assertTrue(current['agent']['aux_enable'])
        self.assertEqual(current['models']['value'],baseline['models']['value'])
        a=actor()
        self.assertEqual(type(a).__name__,config.ACTOR_CLASS_NAME)
        self.assertEqual(sum(p.numel() for p in a.parameters()),936012)
        self.assertEqual(a.mlp[0].in_features,1298)
        self.assertFalse(any(isinstance(m,torch.nn.LayerNorm) for m in a.modules()))
        for spec in [base.protocol.TaskSpec('Unknown','VTP','Downsample32',4,config.POLICY_VARIANT),
                     base.protocol.TaskSpec('Cuboid','VTP','Full',4,config.POLICY_VARIANT)]:
            with self.assertRaises(ValueError):config.task_id(spec)

    def test_registration_pickle_and_physical_protocol(self):
        captured={}
        stubs={'gymnasium':types.SimpleNamespace(register=lambda **kw:captured.update({kw['id']:kw})),
               'isaaclab.utils':types.SimpleNamespace(configclass=lambda cls:cls),
               'paper_grasping_offline.scene':types.SimpleNamespace(PaperGraspCfg=type('Cfg',(),{}))}
        with patch.dict(sys.modules,stubs):
            config.register_task(base.protocol.ALL_TASKS[TASK])
            entry=captured[TASK]
            cfg=pickle.loads(pickle.dumps(entry['kwargs']['env_cfg_entry_point']()))
            self.assertEqual(cfg.task_id,TASK)
            self.assertEqual(cfg.grouped_tactile_groups,{'down':('left_down','right_down'),'inner':('left','right')})
            self.assertEqual(cfg.grouped_tactile_history_frames,1)
            self.assertEqual(cfg.reliability_indentation_threshold_mm,.05)
            self.assertEqual(cfg.reliability_contact_area_threshold,.01)
            self.assertIn('no_renormalization',cfg.grouped_tactile_fusion_equation)
        class Replaceable(types.SimpleNamespace):
            def replace(self,**values):return type(self)(**{**vars(self),**values})
        class Base:
            def __post_init__(self):pass
        tree=ast.parse((base.PACKAGE/'scene.py').read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PaperGraspCfg')
        post=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__post_init__')
        module=ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name='Cfg',bases=[ast.Name(id='Base',ctx=ast.Load())],
            keywords=[],body=[post],decorator_list=[])],type_ignores=[]))
        ns=dict(Base=Base,OBJECTS=base.protocol.OBJECTS,observation_dims=base.protocol.observation_dims,
            training_bounds=base.protocol.training_bounds,episode_steps=base.protocol.episode_steps,
            settled_center_height=base.protocol.settled_center_height,CAN_RANDOM_CENTER_X=.58,CAN_RANDOM_CENTER_Y=0.,
            sim_utils=types.SimpleNamespace(CuboidCfg=Replaceable,CylinderCfg=Replaceable,PreviewSurfaceCfg=Replaceable))
        exec(compile(module,'actual_scene_post_init','exec'),ns)
        configs=[]
        for variant in ['vtp_concat',config.POLICY_VARIANT]:
            c=ns['Cfg']();c.object_name,c.modality,c.reward_version='Cuboid','VTP',4
            c.policy_variant,c.vision_profile,c.evaluation=variant,'Downsample32',False
            c.sim,c.decimation=Replaceable(dt=1/60),1
            c.can=Replaceable(spawn=Replaceable(rigid_props={'mass':.1},collision_props=Replaceable(rest_offset=.0005)),
                              init_state=Replaceable(pos=(0.,0.,0.)))
            c.box_floor=Replaceable(init_state=Replaceable(pos=(.66,0.,.0144)),spawn=Replaceable(
                size=(.45,.522,.0288),collision_props=Replaceable(rest_offset=.0005)))
            c.success_lift_delta=.035;c.__post_init__()
            configs.append({k:v for k,v in vars(c).items() if k not in ('policy_variant','observation_space')})
        self.assertEqual(configs[0],configs[1])

    def test_attention_residual_group_order_and_independent_parameters(self):
        a=actor();obs=sample();t1,t2,extra=a.encode_groups(obs,True)
        tokens=torch.stack([obs[k] for k in KEYS],1)+a.sensor_embedding
        down,inner=tokens[:,2:],tokens[:,:2]
        expected_down=down+a.down_attention(down,down,down,need_weights=False)[0]
        expected_inner=inner+a.inner_attention(inner,inner,inner,need_weights=False)[0]
        torch.testing.assert_close(t1,expected_down.flatten(1))
        torch.testing.assert_close(t2,expected_inner.flatten(1))
        self.assertEqual((t1.shape,t2.shape),((3,512),(3,512)))
        self.assertNotEqual(a.down_attention.in_proj_weight.data_ptr(),a.inner_attention.in_proj_weight.data_ptr())
        for key in ['grouped_down_attention_weights','grouped_inner_attention_weights']:
            self.assertEqual(extra[key].shape,(3,4,2,2))
            torch.testing.assert_close(extra[key].sum(-1),torch.ones(3,4,2))
        changed=dict(obs);changed[KEYS[0]]=torch.randn_like(obs[KEYS[0]])*5
        new_down,new_inner,new_extra=a.encode_groups(changed,True)
        torch.testing.assert_close(new_down,t1,rtol=0,atol=0)
        self.assertFalse(torch.allclose(new_inner,t2))
        self.assertGreater(float((new_extra['grouped_inner_attention_weights']-extra['grouped_inner_attention_weights']).abs().max()),1e-6)

    def test_four_contact_cases_complementarity_boundary_and_input_order(self):
        a=actor();areas=torch.tensor([[0.,0.,0.,0.],[0.,0.,.01,0.],[.01,0.,0.,0.],[0.,.01,0.,.01]])
        o,p=torch.rand(4,1),torch.rand(4,18)
        with patch.object(a.alpha_gate,'forward',return_value=torch.full((4,1),.8)) as gate:
            alpha,wd,wi,cd,ci=a.gate(o,p,areas)
        torch.testing.assert_close(gate.call_args.args[0],torch.cat((o,p,areas),-1),rtol=0,atol=0)
        torch.testing.assert_close(wd[:,0],torch.tensor([0.,.8,0.,.8]))
        torch.testing.assert_close(wi[:,0],torch.tensor([0.,0.,.2,.2]))
        self.assertEqual(cd[:,0].tolist(),[0.,1.,0.,1.])
        self.assertEqual(ci[:,0].tolist(),[0.,0.,1.,1.])
        self.assertTrue(((wd+wi)<=1).all())
        below=torch.full((4,4),.00999)
        self.assertFalse(a.gate(o,p,below)[1].any());self.assertFalse(a.gate(o,p,below)[2].any())
        for bad in [torch.full((4,4),float('nan')),torch.full((4,4),-.01),torch.full((4,4),1.01)]:
            with self.assertRaises(ValueError):a.gate(o,p,bad)

    def test_four_block_concat_post_attention_mask_and_visual_bypass(self):
        a=actor();obs=sample(2);obs[config.CONTACT_KEY].zero_()
        with torch.no_grad():
            a.down_attention.out_proj.bias.fill_(7.);a.inner_attention.out_proj.bias.fill_(-3.)
        with patch.object(a.mlp[0],'forward',wraps=a.mlp[0].forward) as first:
            mean,_,_=a.compute({'states':obs})
        fused=first.call_args.args[0]
        torch.testing.assert_close(fused[:,:256],obs[config.VISION_KEY],rtol=0,atol=0)
        self.assertFalse(fused[:,256:1280].any())
        torch.testing.assert_close(fused[:,1280:],obs['proprio_obs'],rtol=0,atol=0)
        changed=dict(obs)
        for k in KEYS:changed[k]=torch.randn_like(obs[k])*20
        torch.testing.assert_close(a.compute({'states':changed})[0],mean,rtol=0,atol=0)
        obs[config.CONTACT_KEY][:,2]=.01
        with patch.object(a.mlp[0],'forward',wraps=a.mlp[0].forward) as first:
            active,_,extra=a.compute({'states':obs})
        t1,t2,_=a.encode_groups(obs)
        fused=first.call_args.args[0]
        torch.testing.assert_close(fused[:,256:768],extra['grouped_down_weight_values']*t1)
        self.assertFalse(fused[:,768:1280].any())
        changed=dict(obs);changed[KEYS[0]]=torch.randn_like(obs[KEYS[0]])*20;changed[KEYS[1]]=torch.randn_like(obs[KEYS[1]])*20
        torch.testing.assert_close(a.compute({'states':changed})[0],active,rtol=0,atol=0)

    def test_gradients_for_both_groups_attention_gate_and_closed_groups(self):
        a=actor();obs={k:v.requires_grad_() for k,v in sample().items()}
        mean,_,extra=a.compute({'states':obs});(mean.square().sum()+extra['aux_loss']).backward()
        for key in [config.VISION_KEY,*KEYS,'proprio_obs']:
            self.assertGreater(float(obs[key].grad.abs().sum()),0.)
        for key in base.protocol.CRITIC_DIMS:self.assertIsNone(obs[key].grad)
        for attention in [a.down_attention,a.inner_attention]:
            for grad in attention.in_proj_weight.grad.chunk(3):self.assertGreater(float(grad.abs().sum()),0.)
        for module in [a.alpha_gate,a.occlusion_head]:
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None),0.)
        a=actor();obs={k:v.requires_grad_() for k,v in sample().items()};obs[config.CONTACT_KEY]=torch.zeros(3,4)
        a.compute({'states':obs})[0].square().sum().backward()
        for key in KEYS:self.assertFalse(obs[key].grad.any())

    def test_auxiliary_label_privileged_whitelist_and_inference(self):
        a=actor();obs=sample();obs[config.LABEL_KEY].zero_()
        expected,_,first=a.compute({'states':obs})
        changed=dict(obs);changed[config.LABEL_KEY]=torch.ones(3,1)
        for k in base.protocol.CRITIC_DIMS:changed[k]=torch.randn_like(obs[k])*1e6
        actual,_,second=a.compute({'states':changed})
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        self.assertFalse(torch.equal(first['aux_loss'],second['aux_loss']))
        inference={k:obs[k] for k in base.protocol.ALL_TASKS[TASK].actor_keys}
        a.eval();torch.testing.assert_close(a.compute({'states':inference})[0],expected,rtol=0,atol=0)
        a.train()
        with torch.no_grad():torch.testing.assert_close(a.compute({'states':inference})[0],expected,rtol=0,atol=0)
        with self.assertRaisesRegex(ValueError,'auxiliary labels'):a.compute({'states':inference})
        for bad in [torch.full((3,1),float('nan')),torch.full((3,1),2.)]:
            changed=dict(obs);changed[config.LABEL_KEY]=bad
            with self.assertRaises(ValueError):a.compute({'states':changed})

    def test_scaler_preserves_contact_and_auxiliary_units(self):
        from skrl.utils.spaces.torch import flatten_tensorized_space,unflatten_tensorized_space
        space,_=base.spaces(DIMS);scaler=base.models.PaperStateScaler(space,device='cpu')
        obs=sample();obs[config.CONTACT_KEY]=torch.tensor([[0.,.01,.02,.03],[.2,.3,.4,.5],[1.,0.,.7,.8]])
        flat=flatten_tensorized_space(obs);scaled=scaler(flat,train=True)
        restored=unflatten_tensorized_space(space,scaled)
        for key in [config.CONTACT_KEY,config.LABEL_KEY]:
            torch.testing.assert_close(restored[key],obs[key],rtol=0,atol=0)

    def test_single_frame_cache_depth_contact_repeat_and_partial_reset(self):
        cache=config.observation_state(2,'cpu');v=torch.zeros(2,256);t=torch.zeros(2,4,256);d=depth()
        d['depth_mm'][0,2,0,0]=28.375  # One of 100 pixels indented: area exactly 1%.
        first=cache.update(v,t,None,7,**d)
        self.assertAlmostEqual(float(first[config.CONTACT_KEY][0,2]),.01)
        repeated=cache.update(v+99,t+99,None,7,**depth())
        for k in first:torch.testing.assert_close(first[k],repeated[k],rtol=0,atol=0)
        cache.reset([0]);partial=cache.update(v+2,t+2,None,7,**depth())
        self.assertEqual(partial[config.VISION_KEY][:,0].tolist(),[2.,0.])
        self.assertFalse(partial[config.CONTACT_KEY].any())
        newer=cache.update(v+3,t+3,None,8,**depth())
        self.assertEqual(newer[config.VISION_KEY][:,0].tolist(),[3.,3.])
        self.assertFalse(first[config.VISION_KEY].any())
        d=depth();d['depth_mm'].zero_()
        with self.assertRaises(ValueError):cache.update(v,t,None,9,**d)

    def test_actual_environment_current_frame_and_label_hooks(self):
        env=object.__new__(base.environment_class_without_isaac());n=2
        env.device,env.num_envs,env.common_step_counter='cpu',n,0
        env.cfg=types.SimpleNamespace(modality='VTP',reward_version=4,policy_variant=config.POLICY_VARIANT,
            vision_profile='Downsample32',observation_space=DIMS,reliability_indentation_threshold_mm=.05,
            reliability_contact_area_threshold=.01)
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
        env._body_idx=0;env.predictor=Mock(return_value=torch.full((n,1),.25))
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
        self.assertTrue((first[config.LABEL_KEY]==.25).all())
        config.validate_observations(env,first)

    def test_real_ppo_update_diagnostics_and_exact_save_restore(self):
        from skrl.utils.spaces.torch import flatten_tensorized_space
        obs_space,action_space=base.spaces(DIMS)
        wrapped=types.SimpleNamespace(observation_space=obs_space,action_space=action_space,device='cpu',num_envs=2)
        settings=runtime.agent_configuration('VTP',config.POLICY_VARIANT)
        settings['agent'].update(rollouts=4,learning_epochs=1,mini_batches=2)
        settings['agent']['experiment'].update(write_interval=0,checkpoint_interval=0)
        manifest={'spec':base.protocol.ALL_TASKS[TASK].to_dict()}
        agent=runtime.build_agent(wrapped,settings,training=True,manifest=manifest)
        agent.init(trainer_cfg={'timesteps':4});agent.set_running_mode('train')
        before={k:v.detach().clone() for k,v in agent.policy.state_dict().items()}
        for step in range(4):
            obs=flatten_tensorized_space(sample(2))
            with torch.no_grad():actions,_,_=agent.act(obs,step,4)
            agent.record_transition(obs,actions,torch.ones(2,1),obs,torch.zeros(2,1,dtype=torch.bool),
                torch.zeros(2,1,dtype=torch.bool),{},step,4)
            agent.post_interaction(step,4)
        for key in ['down_attention.in_proj_weight','inner_attention.in_proj_weight','alpha_gate.0.weight','occlusion_head.0.weight']:
            self.assertFalse(torch.equal(before[key],agent.policy.state_dict()[key]))
        for metric in ['Policy / grouped_alpha','Policy / grouped_down_weight','Policy / grouped_inner_weight','Auxiliary / grouped_occlusion_mse']:
            self.assertIn(metric,agent.tracking_data)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'agent.pt';agent.save(str(path))
            restored=runtime.build_agent(wrapped,settings,training=False,manifest=manifest)
            restored.init(trainer_cfg={'timesteps':4});restored.load(str(path))
            with torch.no_grad():
                expected=agent.policy.compute({'states':agent._state_preprocessor(obs,train=False)})[0]
                actual=restored.policy.compute({'states':restored._state_preprocessor(obs,train=False)})[0]
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        self.assertEqual(int(agent.paper_identity.completed_steps),4)

    def test_run_predictor_restore_cross_method_rejection_and_source_migration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'predictor.pt';source.write_bytes(b'test-predictor-artifact')
            cfg=OfflineConfig(task_id=TASK,modality='VTP',policy_variant=config.POLICY_VARIANT,reward_version=4,
                object_name='Cuboid',seed=42,scene=types.SimpleNamespace(num_envs=2),occlusion_predictor=str(source),encoder_artifact='',
                robot_joint_pos_noise=.03,robot_joint_vel_noise=.1,action_noise_scale=.01)
            env=types.SimpleNamespace(cfg=cfg,encoders=EncoderStub(),scene_hash='scene',scene_identity={},perception_execution={})
            run=root/'run';manifest=runtime.save_run(env,runtime.agent_configuration('VTP',config.POLICY_VARIANT),run,['test'],200000)
            self.assertIn('params/occlusion_predictor.pt',manifest['files'])
            (run/'checkpoints').mkdir();checkpoint=run/'checkpoints/agent_200000.pt'
            digest=torch.tensor(list(bytes.fromhex(base.artifacts.json_hash(manifest))),dtype=torch.uint8)
            torch.save({'paper_manifest':{'digest':digest}},checkpoint)
            restored,_,_=runtime.restored_cfg(TASK,checkpoint,evaluation=True,num_envs=2)
            self.assertEqual(Path(restored.occlusion_predictor),run/'params/occlusion_predictor.pt')
            for wrong in ['TacEx-Paper-VTPConcat-Downsample32-Drawer-Occlusion-Cuboid-v3',
                          'TacEx-Paper-ReliabilityGate-Downsample32-Drawer-Occlusion-Cuboid-v3']:
                with self.assertRaises(ValueError):base.artifacts.load_run(checkpoint,wrong)
            broken=deepcopy(manifest);broken['spec']['policy_variant']='vtp_concat'
            base.artifacts.write_json(run/'params/manifest.json',broken)
            with self.assertRaisesRegex(ValueError,'method mismatch'):base.artifacts.load_run(checkpoint,TASK)
        compatibility=base.bootstrap.offline_module('compatibility')
        for prior in [compatibility.BEFORE_GROUPED_TACTILE_GATE,compatibility.BEFORE_PER_SENSOR_3FRAME,compatibility.BEFORE_VTP_CONCAT]:
            with self.assertWarns(UserWarning):base.artifacts.verify_code({'files':prior})
        unknown=base.artifacts.code_identity()['files'];unknown['source/tacex_tasks/tacex_tasks/paper_grasping/methods/grouped_tactile_gate/actor.py']='unknown'
        with self.assertRaises(ValueError):base.artifacts.verify_code({'files':unknown})


if __name__=='__main__':unittest.main(verbosity=2)
