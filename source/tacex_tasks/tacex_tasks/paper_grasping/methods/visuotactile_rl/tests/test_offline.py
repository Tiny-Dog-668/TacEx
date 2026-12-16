"""CPU contracts for the hard-gated PPO adaptation; never starts Isaac/GPU."""

import ast
from copy import deepcopy
import csv
import json
from pathlib import Path
import pickle
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import torch

REPO = next(p for p in Path(__file__).resolve().parents if (p / "scripts/paper_grasping/_bootstrap.py").is_file())
sys.path.insert(0, str(REPO / "source/tacex_tasks/test"))
import test_paper_grasping_offline as base

config = base.bootstrap.offline_module("methods.visuotactile_rl.config")
nogate_config = base.bootstrap.offline_module("methods.visuotactile_rl.config_nogate")
methods = base.bootstrap.offline_module("methods")
state = base.bootstrap.offline_module("methods.visuotactile_rl.observations")
runtime = base.bootstrap.offline_module("runtime")
artifacts = base.artifacts
TASK = "TacEx-Paper-VisuotactileRL-Full-Drawer-Occlusion-Cuboid-v3"
NOGATE_TASK = "TacEx-Paper-VisuotactileRL-NoGate-Downsample32-Drawer-Occlusion-Cuboid-v3"
DIMS = base.protocol.observation_dims("VTP", 4, "visuotactile_rl")


class OfflineConfig(types.SimpleNamespace):
    def to_dict(self):
        return vars(self)


class EncoderArtifactStub:
    def save(self, path):
        torch.save({"test_encoder": torch.tensor([1.])}, path)


def depths(n=2, height=10, width=10):
    return dict(depth_mm=torch.full((n, 4, height, width), 34., dtype=torch.float64),
                surface_mm=[28.5]*4, gel_mm=[4.5]*4)


def sensor_env(n=2):
    env = types.SimpleNamespace(num_envs=n, cfg=types.SimpleNamespace(
        visuotactile_indentation_threshold_mm=.05, visuotactile_contact_area_threshold=.01))
    for name in base.protocol.SENSORS:
        sensor = types.SimpleNamespace(data=types.SimpleNamespace(output={
            "height_map": torch.full((n,10,10),34.,dtype=torch.float64)}),
            cfg=types.SimpleNamespace(sensor_camera_cfg=types.SimpleNamespace(resolution=(10,10)),
                optical_sim_cfg=types.SimpleNamespace(gelpad_height=.0045,gelpad_to_camera_min_distance=.024)))
        setattr(env, f"gsmini_{name}", sensor)
    return env


class VisuotactileRLTests(unittest.TestCase):
    def actor_and_observations(self, gate=1.):
        obs_space, action_space = base.spaces(DIMS)
        actor = base.models.make_actor(obs_space, action_space, "cpu",
            runtime.agent_configuration("VTP", "visuotactile_rl")["models"]["policy"])
        obs = base.sample_obs(n=3, dims=DIMS)
        obs[config.GATE_KEY].fill_(gate)
        return actor, obs

    def test_six_tasks_factory_shared_configuration_and_whitelist(self):
        specs = [s for s in base.protocol.METHOD_TASKS.values() if s.policy_variant == "visuotactile_rl"]
        self.assertEqual((len(specs), len(base.protocol.ALL_TASKS), sum(DIMS.values())), (6,159,3889))
        for spec in specs:
            self.assertEqual(spec.modality,"VTP")
            self.assertEqual(base.protocol.episode_steps(spec.reward_version),150)
            self.assertEqual(base.protocol.training_bounds(spec.reward_version),(.515,.640,-.1192,.1326))
            self.assertEqual(set(spec.actor_keys),set(DIMS)-set(base.protocol.CRITIC_DIMS))
            self.assertEqual(base.protocol.sensor_execution(spec.modality,spec.reward_version),{"vision":True,"touch":True})
        cfg = runtime.agent_configuration("VTP","visuotactile_rl")
        expected = deepcopy(runtime.agent_configuration("VTP")["agent"])
        expected["aux_enable"] = False
        self.assertEqual(cfg["agent"],expected)
        self.assertEqual(cfg["models"]["value"],{"class":"PaperCritic"})
        self.assertEqual(cfg["trainer"]["timesteps"],200000)
        self.assertFalse(methods.requires_occlusion_predictor(types.SimpleNamespace(modality="VTP",policy_variant="visuotactile_rl")))
        actor,_ = self.actor_and_observations()
        self.assertEqual(type(actor).__name__,config.ACTOR_CLASS_NAME)
        self.assertFalse(any(isinstance(m,(torch.nn.GRU,torch.nn.MultiheadAttention)) for m in actor.modules()))
        wrong=deepcopy(cfg["models"]["policy"]);wrong["class"]="GelFusionActor"
        with self.assertRaisesRegex(ValueError,"does not match"):
            base.models.make_actor(*base.spaces(DIMS),"cpu",wrong)

    def test_registration_configuration_is_pickleable_and_saves_gate_contract(self):
        captured={}
        stubs={"gymnasium":types.SimpleNamespace(register=lambda **kw:captured.update({kw["id"]:kw})),
            "isaaclab.utils":types.SimpleNamespace(configclass=lambda cls:cls),
            "paper_grasping_offline.scene":types.SimpleNamespace(PaperGraspCfg=type("Cfg",(),{}))}
        with patch.dict(sys.modules,stubs):
            for spec in base.protocol.METHOD_TASKS.values():
                if spec.policy_variant=="visuotactile_rl": config.register_task(spec)
            # Keep the registration module alive during pickle import lookup;
            # patch.dict removes modules created inside its context on exit.
            self.assertEqual(len(captured),6)
            names=set()
            for entry in captured.values():
                cls=entry["kwargs"]["env_cfg_entry_point"];names.add(cls.__name__)
                cfg=pickle.loads(pickle.dumps(cls()))
                self.assertEqual(cfg.visuotactile_history_frames,3)
                self.assertEqual(cfg.visuotactile_history_order,"oldest_to_newest")
                self.assertEqual((cfg.visuotactile_indentation_threshold_mm,cfg.visuotactile_contact_area_threshold),(.05,.01))
                self.assertEqual(cfg.visuotactile_gate_definition,config.GATE_DEFINITION)
            self.assertEqual(len(names),6)

    def test_nogate_changes_only_effective_gate_and_preserves_learning_inputs(self):
        actor, obs = self.actor_and_observations(gate=0.)
        cfg = runtime.agent_configuration("VTP", nogate_config.POLICY_VARIANT)
        original_cfg = runtime.agent_configuration("VTP", "visuotactile_rl")
        self.assertEqual(cfg["models"]["policy"]["class"], nogate_config.ACTOR_CLASS_NAME)
        comparable = deepcopy(cfg)
        comparable["models"]["policy"].update(
            {key: original_cfg["models"]["policy"][key] for key in ("class", "policy_variant")})
        self.assertEqual(comparable, original_cfg)
        new = base.models.make_actor(*base.spaces(DIMS), "cpu", cfg["models"]["policy"])
        new.load_state_dict(actor.state_dict(), strict=True)
        self.assertEqual(base.protocol.observation_dims("VTP", 4, nogate_config.POLICY_VARIANT), DIMS)
        self.assertEqual(base.protocol.ALL_TASKS[NOGATE_TASK].actor_keys, base.protocol.ALL_TASKS[TASK].actor_keys)
        self.assertEqual(artifacts.state_hash(new.state_dict()), artifacts.state_hash(actor.state_dict()))
        mean, _, extra = new.compute({"states": obs})
        torch.testing.assert_close(extra[config.GATE_KEY], torch.ones(3, 1), rtol=0, atol=0)
        open_obs = deepcopy(obs)
        open_obs[config.GATE_KEY].fill_(1.)
        torch.testing.assert_close(mean, actor.compute({"states": open_obs})[0], rtol=0, atol=0)
        torch.testing.assert_close(mean, new.compute({"states": open_obs})[0], rtol=0, atol=0)
        altered = deepcopy(obs)
        for key in base.protocol.TACTILE_KEYS:
            altered[key] = torch.randn_like(obs[key]) * 10
        self.assertFalse(torch.allclose(mean, new.compute({"states": altered})[0]))
        mean.square().sum().backward()
        self.assertGreater(new.tactile_proj[1].weight.grad.abs().sum().item(), 0.)

    def test_nogate_registers_one_serializable_cuboid_downsample_task(self):
        specs = [s for s in base.protocol.CURRENT_TASKS.values()
                 if s.policy_variant == nogate_config.POLICY_VARIANT]
        self.assertEqual({s.object_name for s in specs},set(base.protocol.OBJECTS))
        self.assertIn(NOGATE_TASK,[s.task_id for s in specs])
        captured = {}
        stubs = {"gymnasium": types.SimpleNamespace(register=lambda **kw: captured.update(kw)),
                 "isaaclab.utils": types.SimpleNamespace(configclass=lambda cls: cls),
                 "paper_grasping_offline.scene": types.SimpleNamespace(PaperGraspCfg=type("Cfg", (), {}))}
        with patch.dict(sys.modules, stubs):
            nogate_config.register_task(specs[0])
            cls = captured["kwargs"]["env_cfg_entry_point"]
            cfg = pickle.loads(pickle.dumps(cls()))
            self.assertFalse(cfg.visuotactile_contact_gate_enabled)
            self.assertEqual(cfg.policy_variant, nogate_config.POLICY_VARIANT)
            self.assertEqual(cfg.visuotactile_history_frames, 3)
            self.assertTrue(captured["kwargs"]["skrl_cfg_entry_point"].endswith(":ppo_nogate.yaml"))

    def test_actual_scene_post_init_preserves_physics_rewards_and_actions(self):
        class Replaceable(types.SimpleNamespace):
            def replace(self,**values):return type(self)(**{**vars(self),**values})
        class Base:
            def __post_init__(self):pass
        tree=ast.parse((base.PACKAGE/"scene.py").read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="PaperGraspCfg")
        post=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="__post_init__")
        module=ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name="Cfg",bases=[ast.Name(id="Base",ctx=ast.Load())],
            keywords=[],body=[post],decorator_list=[])],type_ignores=[]))
        ns=dict(Base=Base,OBJECTS=base.protocol.OBJECTS,observation_dims=base.protocol.observation_dims,
            training_bounds=base.protocol.training_bounds,episode_steps=base.protocol.episode_steps,
            settled_center_height=base.protocol.settled_center_height,CAN_RANDOM_CENTER_X=.58,CAN_RANDOM_CENTER_Y=0.,
            sim_utils=types.SimpleNamespace(CuboidCfg=Replaceable,CylinderCfg=Replaceable,PreviewSurfaceCfg=Replaceable))
        exec(compile(module,"actual_scene_post_init","exec"),ns)
        for obj in base.protocol.OBJECTS:
            for vision in ("Full","Downsample32"):
                configs=[]
                variants = ("default", "gelfusion", "visuotactile_rl")
                if (obj, vision) == ("Cuboid", "Downsample32"):
                    variants += (nogate_config.POLICY_VARIANT,)
                for variant in variants:
                    cfg=ns["Cfg"]();cfg.object_name,cfg.modality,cfg.reward_version=obj,"VTP",4
                    cfg.policy_variant,cfg.vision_profile,cfg.evaluation=variant,vision,False
                    cfg.sim,cfg.decimation=Replaceable(dt=1/60),1
                    cfg.can=Replaceable(spawn=Replaceable(rigid_props={"mass":.1},collision_props=Replaceable(rest_offset=.0005)),
                        init_state=Replaceable(pos=(0.,0.,0.)))
                    cfg.box_floor=Replaceable(init_state=Replaceable(pos=(.66,0.,.0144)),spawn=Replaceable(
                        size=(.45,.522,.0288),collision_props=Replaceable(rest_offset=.0005)))
                    cfg.success_lift_delta=.035;cfg.__post_init__()
                    expected_dims = dict(default=10549, gelfusion=2616, visuotactile_rl=3889,
                                         visuotactile_rl_nogate=3889)
                    self.assertEqual(sum(cfg.observation_space.values()), expected_dims[variant])
                    configs.append({k:v for k,v in vars(cfg).items() if k not in ("policy_variant","observation_space")})
                for candidate in configs[1:]:
                    self.assertEqual(configs[0], candidate)

    def test_depth_units_pixel_area_boundary_all_sensors_and_release(self):
        d=depths()
        torch.testing.assert_close(state.contact_gate(**d)[0],torch.zeros(2,1))
        for sensor in range(4):
            current=deepcopy(d);current["depth_mm"][0,sensor,0,0]=28.449
            gate,ratios=state.contact_gate(**current)
            self.assertEqual(gate[:,0].tolist(),[1.,0.])
            self.assertAlmostEqual(float(ratios[0,sensor]),.01)
            current["area_threshold"]=.01001
            self.assertFalse(state.contact_gate(**current)[0].any())
            current["area_threshold"]=.01;current["depth_mm"][0,sensor,0,0]=28.451
            self.assertFalse(state.contact_gate(**current)[0].any())
        # An exactly representable subtraction at the threshold is not contact.
        exact=depths();exact["surface_mm"]=[.1]*4;exact["gel_mm"]=[.06]*4
        exact["depth_mm"].fill_(.05)
        self.assertFalse(state.contact_gate(**exact)[0].any())
        # Area at real 128x96 resolution: 122 pixels <1%, 123 pixels >=1%.
        d=depths(n=1,height=96,width=128);d["depth_mm"][0,0].view(-1)[:122]=28.
        self.assertFalse(state.contact_gate(**d)[0].any())
        d["depth_mm"][0,0].view(-1)[122]=28.
        self.assertTrue(state.contact_gate(**d)[0].all())

    def test_depth_reading_has_no_ground_truth_and_rejects_invalid_measurements(self):
        env=sensor_env();extra=config.observation_extras(env)
        self.assertEqual(extra["surface_mm"],[28.5]*4)
        self.assertEqual(extra["gel_mm"],[4.5]*4)
        self.assertFalse(state.contact_gate(**extra)[0].any())
        for value in (None,torch.zeros(2,10),torch.full((2,10,10),float('nan')),
                      torch.full((2,10,10),float('inf')),torch.zeros(2,10,10)):
            env.gsmini_left.data.output["height_map"]=value
            with self.assertRaises(ValueError):state.contact_gate(**config.observation_extras(env))
        for edit in (dict(gel_mm=[.04]*4),dict(surface_mm=[1.]*4),dict(area_threshold=0),
                     dict(indentation_threshold_mm=float('nan')),dict(depth_mm=torch.ones(2,3,10,10))):
            d=depths();d.update(edit)
            with self.assertRaises(ValueError):state.contact_gate(**d)

    def test_three_frame_order_repeat_partial_reset_snapshots_and_current_gate(self):
        history=state.VisuotactileRLObservations(2,"cpu");v=torch.zeros(2,256)
        t=torch.arange(4).view(1,4,1).repeat(2,1,256).float();d=depths()
        first=history.update(v,t,None,10,**d)
        d["depth_mm"][0,0,0,0]=28.
        second=history.update(v+1,t+10,None,11,**d)
        d["depth_mm"].fill_(34.)
        third=history.update(v+2,t+20,None,12,**d)
        self.assertFalse(third[config.GATE_KEY].any())  # no historical-contact latch
        torch.testing.assert_close(third[config.VISION_KEY],torch.cat((v,v+1,v+2),-1))
        for i,key in enumerate(base.protocol.TACTILE_KEYS):
            torch.testing.assert_close(third[key][0].view(3,256)[:,0],torch.tensor([i,i+10,i+20]).float())
        d["depth_mm"].fill_(28.)
        repeat=history.update(v+99,t+99,None,12,**d)
        for key in third:torch.testing.assert_close(repeat[key],third[key],rtol=0,atol=0)
        history.reset([0]);reset=history.update(v+3,t+30,None,12,**d)
        torch.testing.assert_close(reset[config.VISION_KEY][0],(v[0]+3).repeat(3))
        torch.testing.assert_close(reset[config.VISION_KEY][1],third[config.VISION_KEY][1])
        self.assertEqual(reset[config.GATE_KEY][:,0].tolist(),[1.,0.])
        self.assertFalse(first[config.GATE_KEY].any());self.assertEqual(second[config.GATE_KEY][0].item(),1.)

    def test_warmup_reseeds_episode_start_without_advancing_other_lanes(self):
        history=state.VisuotactileRLObservations(2,"cpu");v=torch.ones(2,256);t=torch.ones(2,4,256)
        history.update(v,t,None,7,**depths());saved=history.values[1].clone()
        env=types.SimpleNamespace(cfg=types.SimpleNamespace(policy_variant="visuotactile_rl"),
            common_step_counter=7,episode_length_buf=torch.tensor([0,9]),history=history,
            sim=types.SimpleNamespace(has_rtx_sensors=lambda:True,render=Mock()),
            scene=types.SimpleNamespace(update=Mock()),physics_dt=1/60)
        env.unwrapped=env
        env._get_observations=lambda:{"policy":history.update(v*9,t*9,None,7,**depths())}
        runtime.warmup(env,frames=3)
        torch.testing.assert_close(history.values[0],torch.full((4,3,256),9.))
        torch.testing.assert_close(history.values[1],saved)
        self.assertEqual(history.last_step.tolist(),[7,7])

    def test_real_environment_method_hook_reads_once_and_uses_only_sensor_depth(self):
        env=object.__new__(base.environment_class_without_isaac());n=2
        env.device,env.num_envs,env.common_step_counter="cpu",n,0
        sensors=sensor_env(n)
        env.cfg=types.SimpleNamespace(**vars(sensors.cfg),modality="VTP",reward_version=4,
            policy_variant="visuotactile_rl",vision_profile="Full",observation_space=DIMS)
        for name in base.protocol.SENSORS:setattr(env,f"gsmini_{name}",getattr(sensors,f"gsmini_{name}"))
        env.history=state.VisuotactileRLObservations(n,"cpu")
        env.encoders=Mock(return_value=(torch.ones(n,256),torch.ones(n,4,256)))
        env._touch=Mock(return_value=(torch.zeros(n,4,3,2,2),torch.zeros(n,4)))
        env.third_person_camera=types.SimpleNamespace(data=types.SimpleNamespace(output={"rgb":torch.zeros(n,2,2,3)}))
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
        first=env._get_observations()["policy"];config.validate_observations(env,first)
        # Invalid depth is not reread in the same control step.
        env.gsmini_left.data.output["height_map"]=None
        second=env._get_observations()["policy"]
        self.assertEqual(env.encoders.call_count,1);self.assertEqual(env._touch.call_count,1)
        for key,dim in DIMS.items():
            self.assertEqual(first[key].shape,(n,dim));torch.testing.assert_close(first[key],second[key])
        env.common_step_counter=1
        with self.assertRaisesRegex(ValueError,"height_map"):env._get_observations()

    def test_gate_blocks_features_biases_and_gradients_then_contact_opens_them(self):
        torch.manual_seed(3);actor,obs=self.actor_and_observations(gate=0.)
        mean,_,_=actor.compute({"states":obs})
        altered=deepcopy(obs)
        for key in base.protocol.TACTILE_KEYS:altered[key]=torch.randn_like(obs[key])*100
        torch.testing.assert_close(actor.compute({"states":altered})[0],mean,rtol=0,atol=0)
        mean.square().sum().backward()
        self.assertTrue(all(p.grad is not None and not p.grad.any() for p in actor.tactile_proj.parameters()))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in actor.vision_proj.parameters()),0.)
        actor.zero_grad();obs[config.GATE_KEY].fill_(1);altered[config.GATE_KEY].fill_(1)
        opened=actor.compute({"states":obs})[0]
        self.assertFalse(torch.allclose(opened,actor.compute({"states":altered})[0]))
        opened.square().sum().backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in actor.tactile_proj.parameters()),0.)
        self.assertEqual(opened.shape,(3,5))

    def test_actor_rejects_privileged_leak_and_scaler_preserves_binary_gate(self):
        actor,obs=self.actor_and_observations();mean=actor.compute({"states":obs})[0]
        forbidden=deepcopy(obs)
        for key in base.protocol.CRITIC_DIMS:forbidden[key]=torch.randn_like(obs[key])*1e6
        forbidden.update(aux_occlusion_gt=torch.rand(3,1),tactile_contact_ratio=torch.rand(3,4))
        torch.testing.assert_close(actor.compute({"states":forbidden})[0],mean,rtol=0,atol=0)
        from skrl.utils.spaces.torch import flatten_tensorized_space,unflatten_tensorized_space
        obs[config.GATE_KEY][:,0]=torch.tensor([0.,1.,0.])
        space,_=base.spaces(DIMS);scaler=base.models.PaperStateScaler(space,device="cpu")
        for _ in range(2):out=scaler(flatten_tensorized_space(obs),train=True)
        torch.testing.assert_close(unflatten_tensorized_space(space,out)[config.GATE_KEY],obs[config.GATE_KEY],rtol=0,atol=0)

    def test_frozen_encoders_match_existing_initialization_and_restore(self):
        import torchvision.models
        encoders=base.bootstrap.offline_module("encoders");original=torchvision.models.resnet18
        with patch.object(torchvision.models,"resnet18",side_effect=lambda **kw:original(weights=None)):
            existing=encoders.SelectiveEncoders("VTP");new=encoders.SelectiveEncoders("VTP")
        self.assertEqual(artifacts.state_hash(existing.state_dict()),artifacts.state_hash(new.state_dict()))
        self.assertTrue(all(not p.requires_grad for p in new.parameters()))
        rgb,touch=torch.rand(1,3,224,224),torch.rand(1,4,3,96,128)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"encoders.pt";new.save(path)
            restored=encoders.SelectiveEncoders("VTP",artifact=path)
            for profile in ("Full","Downsample32"):
                for a,b in zip(new(rgb,touch,profile),restored(rgb,touch,profile)):
                    torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_actual_ppo_update_and_exact_checkpoint_restore(self):
        self._check_ppo_update("visuotactile_rl", TASK)
        self._check_ppo_update(nogate_config.POLICY_VARIANT, NOGATE_TASK)

    def _check_ppo_update(self, variant, task):
        from skrl.utils.spaces.torch import flatten_tensorized_space
        obs_space,action_space=base.spaces(DIMS)
        wrapped=types.SimpleNamespace(observation_space=obs_space,action_space=action_space,device="cpu",num_envs=2)
        cfg=runtime.agent_configuration("VTP",variant)
        cfg["agent"].update(rollouts=4,learning_epochs=1,mini_batches=2)
        cfg["agent"]["experiment"].update(write_interval=0,checkpoint_interval=0)
        manifest={"spec":base.protocol.ALL_TASKS[task].to_dict()}
        agent=runtime.build_agent(wrapped,cfg,training=True,manifest=manifest)
        agent.init(trainer_cfg={"timesteps":4});agent.set_running_mode("train")
        before=agent.policy.tactile_proj[1].weight.detach().clone()
        for step in range(4):
            values=base.sample_obs(n=2,dims=DIMS);values[config.GATE_KEY][:,0]=torch.tensor([0.,1.])
            obs=flatten_tensorized_space(values)
            with torch.no_grad():actions,_,_=agent.act(obs,step,4)
            agent.record_transition(obs,actions,torch.ones(2,1),obs,torch.zeros(2,1,dtype=torch.bool),
                torch.zeros(2,1,dtype=torch.bool),{},step,4)
            agent.post_interaction(step,4)
        self.assertFalse(torch.equal(before,agent.policy.tactile_proj[1].weight))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"agent.pt";agent.save(str(path))
            restored=runtime.build_agent(wrapped,cfg,training=False,manifest=manifest)
            restored.init(trainer_cfg={"timesteps":4});restored.load(str(path))
            with torch.no_grad():
                expected=agent.policy.compute({"states":agent._state_preprocessor(obs,train=False)})[0]
                actual=restored.policy.compute({"states":restored._state_preprocessor(obs,train=False)})[0]
            torch.testing.assert_close(expected,actual,rtol=0,atol=0)

    def test_run_save_restore_without_predictor_and_cross_method_rejection(self):
        self._check_run_restore("visuotactile_rl", TASK)
        self._check_run_restore(nogate_config.POLICY_VARIANT, NOGATE_TASK)

    def _check_run_restore(self, variant, task):
        cfg=OfflineConfig(task_id=task,modality="VTP",policy_variant=variant,reward_version=4,
            object_name="Cuboid",seed=42,scene=types.SimpleNamespace(num_envs=2),occlusion_predictor="",encoder_artifact="",
            robot_joint_pos_noise=.03,robot_joint_vel_noise=.1,action_noise_scale=.01,
            visuotactile_indentation_threshold_mm=.05,visuotactile_contact_area_threshold=.01,
            visuotactile_gate_definition=config.GATE_DEFINITION,visuotactile_history_frames=3)
        env=types.SimpleNamespace(cfg=cfg,encoders=EncoderArtifactStub(),scene_hash="scene",scene_identity={},perception_execution={})
        configuration=runtime.agent_configuration("VTP",variant)
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);manifest=runtime.save_run(env,configuration,run,["test"],200000)
            self.assertNotIn("params/occlusion_predictor.pt",manifest["files"])
            self.assertEqual(json.loads((run/"params/env.json").read_text())["visuotactile_gate_definition"],config.GATE_DEFINITION)
            (run/"checkpoints").mkdir();checkpoint=run/"checkpoints/agent_200000.pt"
            digest=torch.tensor(list(bytes.fromhex(artifacts.json_hash(manifest))),dtype=torch.uint8)
            torch.save({"paper_manifest":{"digest":digest}},checkpoint)
            restored,_,_=runtime.restored_cfg(task,checkpoint,evaluation=True,num_envs=2)
            self.assertEqual(restored.occlusion_predictor,"")
            self.assertEqual(restored.visuotactile_history_frames,3)
            for wrong in ("TacEx-Paper-GelFusion-Full-Drawer-Occlusion-Cuboid-v3",
                          "TacEx-Paper-VTP-Full-Drawer-Occlusion-Cuboid-v3"):
                with self.assertRaisesRegex(ValueError,"task/version mismatch"):artifacts.load_run(checkpoint,wrong)
            broken=deepcopy(manifest);broken["spec"]["policy_variant"]="gelfusion"
            artifacts.write_json(run/"params/manifest.json",broken)
            with self.assertRaisesRegex(ValueError,"method mismatch"):artifacts.load_run(checkpoint,task)

    def test_hash_coverage_registered_migration_and_unknown_drift(self):
        files=artifacts.code_identity()["files"];prefix="source/tacex_tasks/tacex_tasks/paper_grasping/methods/visuotactile_rl/"
        self.assertIn(prefix+"actor.py",files);self.assertIn(prefix+"agents/ppo.yaml",files)
        self.assertFalse(any("/tests/" in p or "__pycache__" in p for p in files))
        compatibility=base.bootstrap.offline_module("compatibility")
        for previous in (compatibility.BEFORE_VISUOTACTILE_NO_GATE,compatibility.BEFORE_VISUOTACTILE_RL,compatibility.BEFORE_GELFUSION,compatibility.BEFORE_BUDGET200):
            with self.assertWarns(UserWarning):artifacts.verify_code({"files":previous})
        for original in (compatibility.BEFORE_VISUOTACTILE_RL,files):
            wrong=dict(original);wrong[prefix+"actor.py"]="unknown"
            with self.assertRaises(ValueError):artifacts.verify_code({"files":wrong})
        wrong=dict(files);wrong[prefix+"agents/ppo.yaml"]="unknown"
        with self.assertRaises(ValueError):artifacts.verify_code({"files":wrong})

    def test_terminal_150_and_1300_multiround_parallel_tail_buckets(self):
        env=base.TerminalRewardTests.make_environment();env.cfg.reward_version=4;env.cfg.policy_variant="visuotactile_rl"
        env._trials=base.protocol.schedule_for_version()[:3];env.episode_length_buf.fill_(150);env.episode.hold[0]=4
        env._can.data.root_pos_w[1:,2]=2.0598;env._robot.data.body_link_pos_w[1,0,2]=-.01
        env.reset_terminated,env.reset_time_outs=env._get_dones();env.reset_buf=env.reset_terminated|env.reset_time_outs
        env._get_rewards();rows=env.pop_completed()
        self.assertEqual([r["termination_reason"] for r in rows],["success","collision","timeout"])
        self.assertEqual([r["episode_steps"] for r in rows],[150]*3)
        schedule=base.protocol.schedule_for_version(2);lanes=base.protocol.TrialLanes(schedule,128);seen=[];sizes=[]
        while True:
            batch=[item for lane in range(128) if (item:=lanes.next(lane)) is not None]
            if not batch:break
            seen.extend(batch);sizes.append(len(batch))
        self.assertEqual(len({r["trial_index"] for r in seen}),2600)
        self.assertEqual(sizes[-1],40)
        completed=[{**r,"success":int(r["grid_index"]%2==0),"initial_occlusion":(r["grid_index"]%11)/10} for r in seen]
        with tempfile.TemporaryDirectory() as tmp:
            base.evaluation.aggregate(completed,schedule,Path(tmp),{"spec":base.protocol.ALL_TASKS[TASK].to_dict()})
            for name,count in (("occlusion_levels.csv",5),("occlusion_10pct_bins.csv",11)):
                with (Path(tmp)/name).open() as stream:groups=list(csv.DictReader(stream))
                self.assertEqual(len(groups),count);self.assertEqual(sum(int(r["trials"]) for r in groups),2600)
            summary=json.loads((Path(tmp)/"summary.json").read_text());self.assertTrue(summary["complete"])


if __name__=="__main__":unittest.main(verbosity=2)
