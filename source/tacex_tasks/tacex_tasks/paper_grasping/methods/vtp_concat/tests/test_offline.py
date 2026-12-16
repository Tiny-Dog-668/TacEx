"""CPU checks for current-frame VTP concatenation; never starts Isaac/GPU."""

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

REPO = next(p for p in Path(__file__).resolve().parents if (p / "scripts/paper_grasping/_bootstrap.py").is_file())
sys.path.insert(0, str(REPO / "source/tacex_tasks/test"))
import test_paper_grasping_offline as base

config = base.bootstrap.offline_module("methods.vtp_concat.config")
state = base.bootstrap.offline_module("methods.vtp_concat.observations")
methods = base.bootstrap.offline_module("methods")
runtime = base.bootstrap.offline_module("runtime")
artifacts = base.artifacts
TASK = "TacEx-Paper-VTPConcat-Full-Drawer-Occlusion-Cuboid-v3"
DIMS = base.protocol.observation_dims("VTP", 4, "vtp_concat")


class OfflineConfig(types.SimpleNamespace):
    def to_dict(self): return vars(self)


class EncoderArtifactStub:
    def save(self, path): torch.save({"test_encoder": torch.tensor([1.])}, path)


class ConcatTests(unittest.TestCase):
    def actor(self):
        return base.models.make_actor(*base.spaces(DIMS), "cpu",
            runtime.agent_configuration("VTP", "vtp_concat")["models"]["policy"])

    def test_six_tasks_dimensions_shared_ppo_and_no_predictor(self):
        specs = [s for s in base.protocol.METHOD_TASKS.values() if s.policy_variant == "vtp_concat"]
        self.assertEqual((len(specs),len(base.protocol.ALL_TASKS),sum(DIMS.values())), (6,159,1328))
        for spec in specs:
            self.assertEqual(set(spec.actor_keys), set(DIMS) - set(base.protocol.CRITIC_DIMS))
            self.assertEqual(base.protocol.training_bounds(spec.reward_version), (.515,.640,-.1192,.1326))
            self.assertEqual(base.protocol.episode_steps(spec.reward_version),150)
            self.assertEqual(base.protocol.sensor_execution(spec.modality,spec.reward_version), {"vision":True,"touch":True})
        cfg = runtime.agent_configuration("VTP", "vtp_concat")
        original = deepcopy(runtime.agent_configuration("VTP")["agent"]); original["aux_enable"] = False
        self.assertEqual(cfg["agent"], original)
        self.assertEqual(cfg["models"]["value"], {"class":"PaperCritic"})
        self.assertEqual(cfg["trainer"]["timesteps"],200000)
        self.assertFalse(methods.requires_occlusion_predictor(types.SimpleNamespace(modality="VTP",policy_variant="vtp_concat")))
        self.assertTrue(methods.requires_occlusion_predictor(types.SimpleNamespace(modality="VTP")))
        actor = self.actor()
        self.assertEqual(type(actor).__name__,config.ACTOR_CLASS_NAME)
        self.assertFalse(any(isinstance(m,(torch.nn.GRU,torch.nn.LSTM,torch.nn.MultiheadAttention,torch.nn.LayerNorm)) for m in actor.modules()))
        self.assertEqual(actor.mlp[0].in_features,1298)
        wrong = deepcopy(cfg["models"]["policy"]); wrong["class"] = "PaperActor"
        with self.assertRaises(ValueError): base.models.make_actor(*base.spaces(DIMS),"cpu",wrong)

    def test_six_registration_configs_are_independent_and_pickleable(self):
        captured = {}
        stubs = {"gymnasium":types.SimpleNamespace(register=lambda **kw:captured.update({kw["id"]:kw})),
                 "isaaclab.utils":types.SimpleNamespace(configclass=lambda cls:cls),
                 "paper_grasping_offline.scene":types.SimpleNamespace(PaperGraspCfg=type("Cfg",(),{}))}
        with patch.dict(sys.modules,stubs):
            for spec in base.protocol.METHOD_TASKS.values():
                if spec.policy_variant == "vtp_concat": config.register_task(spec)
            self.assertEqual(len(captured),6)
            self.assertEqual(len({c["kwargs"]["env_cfg_entry_point"].__name__ for c in captured.values()}),6)
            for task,entry in captured.items():
                cfg = pickle.loads(pickle.dumps(entry["kwargs"]["env_cfg_entry_point"]()))
                self.assertEqual(cfg.task_id,task)
                self.assertEqual(cfg.vtp_concat_history_frames,1)
                self.assertEqual(cfg.vtp_concat_input_order,config.INPUT_ORDER)
                self.assertTrue(entry["kwargs"]["skrl_cfg_entry_point"].endswith("vtp_concat.agents:ppo.yaml"))

    def test_physics_reward_and_action_configuration_matches_existing_vtp(self):
        class Replaceable(types.SimpleNamespace):
            def replace(self,**values): return type(self)(**{**vars(self),**values})
        class Base:
            def __post_init__(self): pass
        tree = ast.parse((base.PACKAGE/"scene.py").read_text())
        cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="PaperGraspCfg")
        post = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="__post_init__")
        module = ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name="Cfg",bases=[ast.Name(id="Base",ctx=ast.Load())],
            keywords=[],body=[post],decorator_list=[])],type_ignores=[]))
        ns = dict(Base=Base,OBJECTS=base.protocol.OBJECTS,observation_dims=base.protocol.observation_dims,
            training_bounds=base.protocol.training_bounds,episode_steps=base.protocol.episode_steps,
            settled_center_height=base.protocol.settled_center_height,CAN_RANDOM_CENTER_X=.58,CAN_RANDOM_CENTER_Y=0.,
            sim_utils=types.SimpleNamespace(CuboidCfg=Replaceable,CylinderCfg=Replaceable,PreviewSurfaceCfg=Replaceable))
        exec(compile(module,"actual_scene_post_init","exec"),ns)
        for obj in base.protocol.OBJECTS:
            for vision in ("Full","Downsample32"):
                configs = []
                for variant in ("default","vtp_concat","vt_legacy","reliability_gate","reliability_cross","retac"):
                    cfg = ns["Cfg"](); cfg.object_name,cfg.modality,cfg.reward_version = obj,"VTP",4
                    cfg.policy_variant,cfg.vision_profile,cfg.evaluation = variant,vision,False
                    cfg.sim,cfg.decimation = Replaceable(dt=1/60),1
                    cfg.can = Replaceable(spawn=Replaceable(rigid_props={"mass":.1},collision_props=Replaceable(rest_offset=.0005)),
                        init_state=Replaceable(pos=(0.,0.,0.)))
                    cfg.box_floor = Replaceable(init_state=Replaceable(pos=(.66,0.,.0144)),spawn=Replaceable(
                        size=(.45,.522,.0288),collision_props=Replaceable(rest_offset=.0005)))
                    cfg.success_lift_delta = .035; cfg.__post_init__()
                    self.assertEqual(sum(cfg.observation_space.values()),
                        {"default":10549,"vtp_concat":1328,"vt_legacy":1328,
                         "reliability_gate":10549,"reliability_cross":23093,"retac":13616}[variant])
                    configs.append({k:v for k,v in vars(cfg).items() if k not in ("policy_variant","observation_space")})
                self.assertTrue(all(cfg == configs[0] for cfg in configs[1:]))

    def test_actor_direct_concat_order_whitelist_and_modality_gradients(self):
        actor = self.actor(); obs = base.sample_obs(n=3,dims=DIMS)
        obs = {key:value.requires_grad_() for key,value in obs.items()}
        with patch.object(actor.mlp[0],"forward",wraps=actor.mlp[0].forward) as first:
            mean,_,extra = actor.compute({"states":obs})
        expected = torch.cat([obs[key] for key in (config.VISION_KEY,*base.protocol.TACTILE_KEYS,"proprio_obs")],-1)
        torch.testing.assert_close(first.call_args.args[0],expected,rtol=0,atol=0)
        self.assertEqual((mean.shape,extra),(torch.Size([3,5]),{}))
        changed = dict(obs)
        for key in base.protocol.CRITIC_DIMS: changed[key] = torch.randn_like(obs[key])*1e6
        changed.update(aux_occlusion_gt=torch.rand(3,1),tactile_contact_ratio=torch.rand(3,4),
                       tactile_gate=torch.rand(3,1),aux_contact_gt=torch.rand(3,1))
        torch.testing.assert_close(actor.compute({"states":changed})[0],mean,rtol=0,atol=0)
        mean.square().sum().backward()
        for key in base.protocol.ALL_TASKS[TASK].actor_keys:
            self.assertIsNotNone(obs[key].grad); self.assertGreater(float(obs[key].grad.abs().sum()),0.)
        for key in base.protocol.CRITIC_DIMS: self.assertIsNone(obs[key].grad)
        for key in base.protocol.ALL_TASKS[TASK].actor_keys:
            altered = dict(changed); altered[key] = torch.randn_like(obs[key])*10
            self.assertFalse(torch.allclose(actor.compute({"states":altered})[0],mean))

    def test_current_frame_cache_reset_repeat_snapshots_and_render_warmup(self):
        cache = state.CurrentFrameObservations(2,"cpu"); v = torch.zeros(2,256); t = torch.zeros(2,4,256)
        first = cache.update(v,t,None,7)
        duplicate = cache.update(v+99,t+99,None,7)
        for key in first: torch.testing.assert_close(first[key],duplicate[key],rtol=0,atol=0)
        cache.reset([0]); partial = cache.update(v+2,t+2,None,7)
        self.assertEqual(partial[config.VISION_KEY][:,0].tolist(),[2.,0.])
        for key in base.protocol.TACTILE_KEYS: self.assertEqual(partial[key][:,0].tolist(),[2.,0.])
        newer = cache.update(v+3,t+3,None,8)
        self.assertTrue((newer[config.VISION_KEY]==3).all()); self.assertFalse(first[config.VISION_KEY].any())
        env = types.SimpleNamespace(cfg=types.SimpleNamespace(policy_variant="vtp_concat"),common_step_counter=8,
            episode_length_buf=torch.tensor([0,4]),history=cache,physics_dt=1/60,
            sim=types.SimpleNamespace(has_rtx_sensors=lambda:True,render=Mock()),scene=types.SimpleNamespace(update=Mock()))
        env.unwrapped = env
        env._get_observations = lambda:{"policy":cache.update(v+5,t+5,None,8)}
        runtime.warmup(env)
        self.assertEqual(cache.values[:,0,0].tolist(),[5.,3.])
        with self.assertRaises(ValueError): cache.update(torch.zeros(2,512),t,None,9)

    def test_actual_environment_uses_frozen_global_encoders_once(self):
        env = object.__new__(base.environment_class_without_isaac()); n=2
        env.device,env.num_envs,env.common_step_counter = "cpu",n,0
        env.cfg = types.SimpleNamespace(modality="VTP",reward_version=4,policy_variant="vtp_concat",
            vision_profile="Full",observation_space=DIMS)
        env.history = state.CurrentFrameObservations(n,"cpu")
        env.encoders = Mock(return_value=(torch.ones(n,256),torch.ones(n,4,256)))
        env._touch = Mock(return_value=(torch.zeros(n,4,3,2,2),torch.zeros(n,4)))
        env.third_person_camera = types.SimpleNamespace(data=types.SimpleNamespace(output={"rgb":torch.zeros(n,2,2,3)}))
        env._rgb = lambda raw,h,w:torch.zeros(n,3,h,w)
        env._feature_step,env._features = -1,None; env._previous_tcp = None
        env._previous_tcp_valid = torch.zeros(n,dtype=torch.bool); env._tcp_world = lambda:torch.zeros(n,3)
        env._body_idx=0; env.predictor=None
        env._robot = types.SimpleNamespace(data=types.SimpleNamespace(joint_pos=torch.rand(n,9),joint_vel=torch.rand(n,9),
            body_link_pos_w=torch.rand(n,9,3),body_link_quat_w=torch.rand(n,9,4),
            body_link_lin_vel_w=torch.rand(n,9,3),body_link_ang_vel_w=torch.rand(n,9,3)))
        env._can = types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=torch.rand(n,3),root_quat_w=torch.rand(n,4),
            root_lin_vel_w=torch.rand(n,3),root_ang_vel_w=torch.rand(n,3)))
        env.scene = types.SimpleNamespace(env_origins=torch.zeros(n,3))
        first = env._get_observations()["policy"]; second = env._get_observations()["policy"]
        self.assertEqual(env.encoders.call_count,1); self.assertEqual(env._touch.call_count,1)
        for key,dim in DIMS.items():
            self.assertEqual(first[key].shape,(n,dim)); torch.testing.assert_close(first[key],second[key])
        self.assertNotIn("aux_occlusion_gt",first); self.assertNotIn("tactile_contact_ratio",first)

    def test_real_ppo_update_and_exact_policy_scaler_restore(self):
        from skrl.utils.spaces.torch import flatten_tensorized_space
        obs_space,action_space = base.spaces(DIMS)
        wrapped = types.SimpleNamespace(observation_space=obs_space,action_space=action_space,device="cpu",num_envs=2)
        cfg = runtime.agent_configuration("VTP","vtp_concat")
        cfg["agent"].update(rollouts=4,learning_epochs=1,mini_batches=2)
        cfg["agent"]["experiment"].update(write_interval=0,checkpoint_interval=0)
        manifest = {"spec":base.protocol.ALL_TASKS[TASK].to_dict()}
        agent = runtime.build_agent(wrapped,cfg,training=True,manifest=manifest)
        agent.init(trainer_cfg={"timesteps":4}); agent.set_running_mode("train")
        before = agent.policy.mlp[0].weight.detach().clone()
        for step in range(4):
            obs = flatten_tensorized_space(base.sample_obs(n=2,dims=DIMS))
            with torch.no_grad(): actions,_,_ = agent.act(obs,step,4)
            agent.record_transition(obs,actions,torch.ones(2,1),obs,torch.zeros(2,1,dtype=torch.bool),
                torch.zeros(2,1,dtype=torch.bool),{},step,4)
            agent.post_interaction(step,4)
        self.assertFalse(torch.equal(before,agent.policy.mlp[0].weight))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"agent.pt"; agent.save(str(path))
            restored=runtime.build_agent(wrapped,cfg,training=False,manifest=manifest)
            restored.init(trainer_cfg={"timesteps":4}); restored.load(str(path))
            with torch.no_grad():
                expected=agent.policy.compute({"states":agent._state_preprocessor(obs,train=False)})[0]
                actual=restored.policy.compute({"states":restored._state_preprocessor(obs,train=False)})[0]
            torch.testing.assert_close(expected,actual,rtol=0,atol=0)
        self.assertEqual(int(agent.paper_identity.completed_steps),4)

    def test_run_artifacts_need_no_predictor_and_reject_cross_method_policies(self):
        cfg = OfflineConfig(task_id=TASK,modality="VTP",policy_variant="vtp_concat",reward_version=4,object_name="Cuboid",seed=42,
            scene=types.SimpleNamespace(num_envs=2),occlusion_predictor="",encoder_artifact="",robot_joint_pos_noise=.03,
            robot_joint_vel_noise=.1,action_noise_scale=.01,vtp_concat_input_order=config.INPUT_ORDER,vtp_concat_history_frames=1)
        env = types.SimpleNamespace(cfg=cfg,encoders=EncoderArtifactStub(),scene_hash="scene",scene_identity={},perception_execution={})
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp); manifest=runtime.save_run(env,runtime.agent_configuration("VTP","vtp_concat"),run,["test"],200000)
            self.assertNotIn("params/occlusion_predictor.pt",manifest["files"])
            (run/"checkpoints").mkdir(); checkpoint=run/"checkpoints/agent_200000.pt"
            digest=torch.tensor(list(bytes.fromhex(artifacts.json_hash(manifest))),dtype=torch.uint8)
            torch.save({"paper_manifest":{"digest":digest}},checkpoint)
            restored,_,_=runtime.restored_cfg(TASK,checkpoint,evaluation=True,num_envs=2)
            self.assertEqual(restored.occlusion_predictor,""); self.assertEqual(restored.vtp_concat_history_frames,1)
            for wrong in ("TacEx-Paper-VTP-Full-Drawer-Occlusion-Cuboid-v3","TacEx-Paper-GelFusion-Full-Drawer-Occlusion-Cuboid-v3"):
                with self.assertRaises(ValueError): artifacts.load_run(checkpoint,wrong)
            broken=deepcopy(manifest); broken["spec"]["policy_variant"]="default"
            artifacts.write_json(run/"params/manifest.json",broken)
            with self.assertRaisesRegex(ValueError,"method mismatch"): artifacts.load_run(checkpoint,TASK)

    def test_runtime_source_hashes_nested_yaml_and_precise_migrations(self):
        files=artifacts.code_identity()["files"]
        prefix="source/tacex_tasks/tacex_tasks/paper_grasping/methods/vtp_concat/"
        self.assertIn(prefix+"actor.py",files); self.assertIn(prefix+"agents/ppo.yaml",files)
        self.assertFalse(any("/tests/" in p or "__pycache__" in p for p in files))
        compatibility=base.bootstrap.offline_module("compatibility")
        for previous in (compatibility.BEFORE_VTP_CONCAT,compatibility.BEFORE_VTT,compatibility.BEFORE_VISUOTACTILE_RL):
            with self.assertWarns(UserWarning): artifacts.verify_code({"files":previous})
        wrong=dict(files); wrong[prefix+"agents/ppo.yaml"]="unknown"
        with self.assertRaises(ValueError): artifacts.verify_code({"files":wrong})


if __name__=="__main__": unittest.main(verbosity=2)
