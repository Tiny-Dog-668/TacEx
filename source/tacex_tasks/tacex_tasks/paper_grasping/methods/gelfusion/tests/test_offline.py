"""CPU-only contract, temporal-state, PPO and artifact checks for GelFusion."""

import ast
from copy import deepcopy
import csv
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import torch

REPO = next(p for p in Path(__file__).resolve().parents if (p / "scripts/paper_grasping/_bootstrap.py").is_file())
sys.path.insert(0, str(REPO / "source/tacex_tasks/test"))
import test_paper_grasping_offline as base

config = base.bootstrap.offline_module("methods.gelfusion.config")
methods = base.bootstrap.offline_module("methods")
state = base.bootstrap.offline_module("methods.gelfusion.observations")
runtime = base.bootstrap.offline_module("runtime")
artifacts = base.artifacts
TASK = "TacEx-Paper-GelFusion-Full-Drawer-Occlusion-Cuboid-v3"
DIMS = base.protocol.observation_dims("VTP", 4, "gelfusion")


class OfflineConfig(types.SimpleNamespace):
    def to_dict(self):
        return vars(self)


class EncoderArtifactStub:
    """Runtime I/O stub; real encoder weight restore is checked separately."""
    def save(self, path):
        torch.save({"test_encoder": torch.tensor([1.])}, path)


class GelFusionTests(unittest.TestCase):
    def actor_and_observations(self):
        obs_space, action_space = base.spaces(DIMS)
        actor = base.models.make_actor(obs_space, action_space, "cpu",
                                      runtime.agent_configuration("VTP", "gelfusion")["models"]["policy"])
        return actor, base.sample_obs(n=3, dims=DIMS)

    def test_six_specs_sensor_requirements_factory_and_shared_ppo(self):
        specs = [s for s in base.protocol.METHOD_TASKS.values() if s.policy_variant == "gelfusion"]
        self.assertEqual(len(specs), 6)
        self.assertEqual(sum(DIMS.values()), 2616)
        self.assertEqual(sum(base.protocol.CRITIC_DIMS.values()), 30)
        for spec in specs:
            self.assertEqual(spec.policy_variant, "gelfusion")
            self.assertEqual(spec.modality, "VTP")
            self.assertEqual(base.protocol.training_bounds(spec.reward_version), (.515, .640, -.1192, .1326))
            self.assertEqual(base.protocol.episode_steps(spec.reward_version), 150)
            self.assertEqual(base.protocol.sensor_execution(spec.modality, spec.reward_version),
                             {"vision": True, "touch": True})
            self.assertEqual(set(spec.actor_keys), set(DIMS) - set(base.protocol.CRITIC_DIMS))
        new = runtime.agent_configuration("VTP", "gelfusion")
        old = runtime.agent_configuration("VTP")
        expected = deepcopy(old["agent"]); expected["aux_enable"] = False
        self.assertEqual(new["agent"], expected)
        self.assertEqual(new["models"]["value"], old["models"]["value"])
        self.assertEqual(new["trainer"]["timesteps"], 200000)
        self.assertFalse(methods.requires_occlusion_predictor(types.SimpleNamespace(modality="VTP", policy_variant="gelfusion")))
        self.assertTrue(methods.requires_occlusion_predictor(types.SimpleNamespace(modality="VTP")))
        actor, _ = self.actor_and_observations()
        self.assertEqual(type(actor).__name__, "GelFusionActor")
        self.assertFalse(any(isinstance(m, torch.nn.GRU) for m in actor.modules()))
        with self.assertRaises(ValueError):
            runtime.agent_configuration("VTP", "unknown_method")
        wrong = deepcopy(new["models"]["policy"]); wrong["class"] = "PaperActor"
        with self.assertRaises(ValueError):
            base.models.make_actor(*base.spaces(DIMS), "cpu", wrong)

    def test_actual_config_post_init_preserves_scene_and_reward(self):
        class Replaceable(types.SimpleNamespace):
            def replace(self, **values):
                return type(self)(**{**vars(self), **values})
        class Base:
            def __post_init__(self):
                pass
        tree = ast.parse((base.PACKAGE / "scene.py").read_text())
        cfg_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PaperGraspCfg")
        post = next(n for n in cfg_class.body if isinstance(n, ast.FunctionDef) and n.name == "__post_init__")
        module = ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name="Cfg",
            bases=[ast.Name(id="Base", ctx=ast.Load())], keywords=[], body=[post], decorator_list=[])], type_ignores=[]))
        ns = dict(Base=Base, OBJECTS=base.protocol.OBJECTS, observation_dims=base.protocol.observation_dims,
            training_bounds=base.protocol.training_bounds, episode_steps=base.protocol.episode_steps,
            settled_center_height=base.protocol.settled_center_height,
            CAN_RANDOM_CENTER_X=.58, CAN_RANDOM_CENTER_Y=0.,
            sim_utils=types.SimpleNamespace(CuboidCfg=Replaceable, CylinderCfg=Replaceable, PreviewSurfaceCfg=Replaceable))
        exec(compile(module, "actual_paper_post_init", "exec"), ns)
        for obj in base.protocol.OBJECTS:
            for profile in ("Full", "Downsample32"):
                settings = []
                for variant in ("default", "gelfusion"):
                    cfg = ns["Cfg"]()
                    cfg.object_name, cfg.modality, cfg.reward_version = obj, "VTP", 4
                    cfg.policy_variant, cfg.vision_profile, cfg.evaluation = variant, profile, False
                    cfg.sim, cfg.decimation = Replaceable(dt=1/60), 1
                    cfg.can = Replaceable(spawn=Replaceable(rigid_props={"mass": .1},
                        collision_props=Replaceable(rest_offset=.0005)), init_state=Replaceable(pos=(0.,0.,0.)))
                    cfg.box_floor = Replaceable(init_state=Replaceable(pos=(.66,0.,.0144)),
                        spawn=Replaceable(size=(.45,.522,.0288), collision_props=Replaceable(rest_offset=.0005)))
                    cfg.success_lift_delta = .035
                    cfg.__post_init__()
                    self.assertEqual(sum(cfg.observation_space.values()), 2616 if variant == "gelfusion" else 10549)
                    settings.append({k:v for k,v in vars(cfg).items() if k not in ("policy_variant", "observation_space")})
                self.assertEqual(settings[0], settings[1])

    def test_actor_whitelist_attention_non_degeneracy_and_gradients(self):
        torch.manual_seed(7)
        actor, obs = self.actor_and_observations()
        mean, std, extra = actor.compute({"states": obs})
        weights = extra["gelfusion_attention_weights"]
        self.assertEqual((tuple(mean.shape), tuple(weights.shape)), ((3,5), (3,4,1,5)))
        torch.testing.assert_close(weights.sum(-1), torch.ones(3,4,1))
        self.assertGreater(float(weights.std()), 1e-5)
        forbidden = {**obs, "aux_occlusion_gt": torch.rand(3,1), "tactile_contact_ratio": torch.rand(3,4)}
        for key in base.protocol.CRITIC_DIMS:
            forbidden[key] = torch.randn_like(obs[key]) * 1e5
        torch.testing.assert_close(actor.compute({"states": forbidden})[0], mean, rtol=0, atol=0)
        changed = deepcopy(obs); changed[config.VISION_KEY][:,:16] += 10
        new_mean, _, new_extra = actor.compute({"states": changed})
        self.assertFalse(torch.allclose(new_mean, mean))
        self.assertFalse(torch.allclose(new_extra["gelfusion_attention_weights"], weights))
        loss = mean.square().mean() + std.sum()
        loss.backward()
        for component in (actor.vision_proj, actor.tactile_proj, actor.attention, actor.mlp, actor.mu):
            grads = [p.grad for p in component.parameters()]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
            self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0.)

    def test_two_frames_differences_repeated_reads_and_partial_reset(self):
        history = state.GelFusionObservations(2, "cpu")
        vision, tactile = torch.zeros(2,256), torch.zeros(2,4,256)
        images = torch.zeros(2,4,3,2,2)
        first = history.update(vision, tactile, images, 10)
        self.assertFalse(first[config.DYNAMIC_KEY].any())
        changed = images.clone(); changed[:,0,:,0,0] = 1
        second = history.update(vision+1, tactile+1, changed, 11)
        torch.testing.assert_close(second[config.DYNAMIC_KEY][:,:2], torch.tensor([[.25,.1875]]).repeat(2,1))
        self.assertFalse(second[config.DYNAMIC_KEY][:,2:].any())
        torch.testing.assert_close(history.vision_values[:,0], vision)
        torch.testing.assert_close(history.vision_values[:,1], vision+1)
        duplicate = history.update(vision+99, tactile+99, torch.ones_like(changed), 11)
        for key in second:
            torch.testing.assert_close(second[key], duplicate[key], rtol=0, atol=0)
        history.reset([0])
        third = history.update(vision+2, tactile+2, torch.ones_like(changed), 11)
        self.assertFalse(third[config.DYNAMIC_KEY][0].any())
        torch.testing.assert_close(history.values[0], torch.full((4,2,256), 2.))
        torch.testing.assert_close(third[config.VISION_KEY][1], second[config.VISION_KEY][1])
        history.update(vision+3, tactile+3, images, 12)
        # Returned snapshots remain immutable when the internal history advances.
        torch.testing.assert_close(second[config.VISION_KEY], torch.cat((vision,vision+1),-1))

    def test_render_only_warmup_reseeds_only_episode_start_lanes(self):
        history = state.GelFusionObservations(2, "cpu")
        v, t, image = torch.ones(2,256), torch.ones(2,4,256), torch.zeros(2,4,3,2,2)
        history.update(v,t,image,7)
        saved = history.values[1].clone()
        env = types.SimpleNamespace(cfg=types.SimpleNamespace(policy_variant="gelfusion"),
            common_step_counter=7, episode_length_buf=torch.tensor([0,9]), history=history,
            sim=types.SimpleNamespace(has_rtx_sensors=lambda:True,render=Mock()),
            scene=types.SimpleNamespace(update=Mock()), physics_dt=1/60)
        env.unwrapped=env
        env._get_observations=lambda: {"policy":history.update(v*9,t*9,torch.ones_like(image),7)}
        runtime.warmup(env,frames=3)
        torch.testing.assert_close(history.values[0],torch.full((4,2,256),9.))
        torch.testing.assert_close(history.values[1],saved)
        self.assertEqual(history.last_step.tolist(),[7,7])
        self.assertFalse(history.dynamic_stats[0].any())

    def test_actual_environment_collects_method_observations_once(self):
        cls=base.environment_class_without_isaac();env=object.__new__(cls);n=2
        env.device,env.num_envs,env.common_step_counter="cpu",n,0
        env.cfg=types.SimpleNamespace(modality="VTP",reward_version=4,policy_variant="gelfusion",
            vision_profile="Full",observation_space=DIMS)
        env.history=state.GelFusionObservations(n,"cpu")
        env.encoders=Mock(return_value=(torch.ones(n,256),torch.ones(n,4,256)))
        env._touch=Mock(return_value=(torch.zeros(n,4,3,2,2),torch.zeros(n,4)))
        env.third_person_camera=types.SimpleNamespace(data=types.SimpleNamespace(output={"rgb":torch.zeros(n,2,2,3)}))
        env._rgb=lambda raw,h,w:torch.zeros(n,3,h,w)
        env._feature_step,env._features=-1,None
        env._previous_tcp=None;env._previous_tcp_valid=torch.zeros(n,dtype=torch.bool)
        env._tcp_world=lambda:torch.zeros(n,3);env._body_idx=0;env.predictor=None
        env._robot=types.SimpleNamespace(data=types.SimpleNamespace(joint_pos=torch.rand(n,9),joint_vel=torch.rand(n,9),
            body_link_pos_w=torch.rand(n,9,3),body_link_quat_w=torch.rand(n,9,4),
            body_link_lin_vel_w=torch.rand(n,9,3),body_link_ang_vel_w=torch.rand(n,9,3)))
        env._can=types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=torch.rand(n,3),
            root_quat_w=torch.rand(n,4),root_lin_vel_w=torch.rand(n,3),root_ang_vel_w=torch.rand(n,3)))
        env.scene=types.SimpleNamespace(env_origins=torch.zeros(n,3))
        first=env._get_observations()["policy"];second=env._get_observations()["policy"]
        self.assertEqual(set(first),set(DIMS));self.assertEqual(env.encoders.call_count,1)
        self.assertEqual(env._touch.call_count,1)
        for key,dim in DIMS.items():self.assertEqual(first[key].shape,(n,dim))
        for key in first:torch.testing.assert_close(first[key],second[key])

    def test_dynamic_units_and_encoder_freeze_shared_weights_exact_restore(self):
        obs_space,_=base.spaces(DIMS);scaler=base.models.PaperStateScaler(obs_space,device="cpu")
        from skrl.utils.spaces.torch import flatten_tensorized_space,unflatten_tensorized_space
        obs=base.sample_obs(n=2,dims=DIMS);obs[config.DYNAMIC_KEY]=torch.tensor([[.25,.1875]*4]*2)
        flat=flatten_tensorized_space(obs)
        output=unflatten_tensorized_space(obs_space,scaler(flat,train=True))
        torch.testing.assert_close(output[config.DYNAMIC_KEY],obs[config.DYNAMIC_KEY],rtol=0,atol=0)
        import torchvision.models
        encoders=base.bootstrap.offline_module("encoders");original=torchvision.models.resnet18
        with patch.object(torchvision.models,"resnet18",side_effect=lambda **kw:original(weights=None)):
            existing=encoders.SelectiveEncoders("VTP");new=encoders.SelectiveEncoders("VTP")
        self.assertEqual(artifacts.state_hash(existing.vision.state_dict()),artifacts.state_hash(new.vision.state_dict()))
        self.assertEqual(artifacts.state_hash(existing.tactile.state_dict()),artifacts.state_hash(new.tactile.state_dict()))
        self.assertTrue(all(not p.requires_grad for p in new.parameters()))
        rgb,touch=torch.rand(1,3,224,224),torch.rand(1,4,3,96,128)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"encoders.pt";new.save(path)
            restored=encoders.SelectiveEncoders("VTP",artifact=path)
            for x,y in zip(new(rgb,touch,"Full"),restored(rgb,touch,"Full")):
                torch.testing.assert_close(x,y,rtol=0,atol=0)

    def test_actual_ppo_update_and_checkpoint_restores_actor_and_scaler(self):
        from skrl.utils.spaces.torch import flatten_tensorized_space
        obs_space,action_space=base.spaces(DIMS)
        wrapped=types.SimpleNamespace(observation_space=obs_space,action_space=action_space,device="cpu",num_envs=2)
        cfg=runtime.agent_configuration("VTP","gelfusion")
        cfg["agent"].update(rollouts=4,learning_epochs=1,mini_batches=2)
        cfg["agent"]["experiment"].update(write_interval=0,checkpoint_interval=0)
        manifest={"spec":base.protocol.ALL_TASKS[TASK].to_dict()}
        agent=runtime.build_agent(wrapped,cfg,training=True,manifest=manifest)
        agent.init(trainer_cfg={"timesteps":4});agent.set_running_mode("train")
        before=agent.policy.attention.in_proj_weight.detach().clone()
        for step in range(4):
            obs=flatten_tensorized_space(base.sample_obs(n=2,dims=DIMS))
            with torch.no_grad():actions,_,_=agent.act(obs,step,4)
            agent.record_transition(obs,actions,torch.ones(2,1),obs,torch.zeros(2,1,dtype=torch.bool),
                                    torch.zeros(2,1,dtype=torch.bool),{},step,4)
            agent.post_interaction(step,4)
        self.assertFalse(torch.equal(before,agent.policy.attention.in_proj_weight))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"agent.pt";agent.save(str(path))
            restored=runtime.build_agent(wrapped,cfg,training=False,manifest=manifest)
            restored.init(trainer_cfg={"timesteps":4});restored.load(str(path))
            with torch.no_grad():
                expected=agent.policy.compute({"states":agent._state_preprocessor(obs,train=False)})[0]
                actual=restored.policy.compute({"states":restored._state_preprocessor(obs,train=False)})[0]
            torch.testing.assert_close(expected,actual,rtol=0,atol=0)

    def test_save_restore_without_predictor_and_cross_method_rejection(self):
        cfg=OfflineConfig(task_id=TASK,modality="VTP",policy_variant="gelfusion",reward_version=4,
            object_name="Cuboid",seed=42,scene=types.SimpleNamespace(num_envs=2),
            occlusion_predictor="",encoder_artifact="",robot_joint_pos_noise=.03,
            robot_joint_vel_noise=.1,action_noise_scale=.01)
        env=types.SimpleNamespace(cfg=cfg,encoders=EncoderArtifactStub(),scene_hash="scene",scene_identity={},
                                  perception_execution={"tactile_rendering":True})
        configuration=runtime.agent_configuration("VTP","gelfusion")
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);manifest=runtime.save_run(env,configuration,run,["test"],200000)
            self.assertNotIn("params/occlusion_predictor.pt",manifest["files"])
            (run/"checkpoints").mkdir();checkpoint=run/"checkpoints/agent_200000.pt"
            digest=torch.tensor(list(bytes.fromhex(artifacts.json_hash(manifest))),dtype=torch.uint8)
            torch.save({"paper_manifest":{"digest":digest}},checkpoint)
            restored,_,_=runtime.restored_cfg(TASK,checkpoint,evaluation=True,num_envs=2)
            self.assertEqual(restored.occlusion_predictor,"")
            self.assertEqual((restored.robot_joint_pos_noise,restored.robot_joint_vel_noise,restored.action_noise_scale),(0.,0.,0.))
            with self.assertRaisesRegex(ValueError,"task/version mismatch"):
                artifacts.load_run(checkpoint,"TacEx-Paper-VTP-Full-Drawer-Occlusion-Cuboid-v3")
            broken=deepcopy(manifest);broken["spec"]["policy_variant"]="default"
            artifacts.write_json(run/"params/manifest.json",broken)
            with self.assertRaisesRegex(ValueError,"method mismatch"):
                artifacts.load_run(checkpoint,TASK)

    def test_runtime_hash_includes_nested_yaml_and_excludes_method_tests(self):
        files=artifacts.code_identity()["files"]
        prefix="source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion/"
        self.assertIn(prefix+"actor.py",files)
        self.assertIn(prefix+"agents/ppo.yaml",files)
        self.assertFalse(any("/tests/" in p or "__pycache__" in p for p in files))
        compatibility=base.bootstrap.offline_module("compatibility")
        with self.assertWarns(UserWarning):artifacts.verify_code({"files":compatibility.BEFORE_GELFUSION})
        wrong=dict(compatibility.BEFORE_GELFUSION);wrong["scripts/paper_grasping/train.py"]="unexpected"
        with self.assertRaises(ValueError):artifacts.verify_code({"files":wrong})

    def test_150_step_terminal_snapshots_and_1300_point_buckets(self):
        env=base.TerminalRewardTests.make_environment()
        env.cfg.reward_version=4;env.cfg.policy_variant="gelfusion"
        env._trials=base.protocol.schedule_for_version()[:3]
        env.episode_length_buf.fill_(150);env.episode.hold[0]=4
        env._can.data.root_pos_w[1:,2]=2.0598
        env._robot.data.body_link_pos_w[1,0,2]=-.01
        env.reset_terminated,env.reset_time_outs=env._get_dones()
        env.reset_buf=env.reset_terminated|env.reset_time_outs;env._get_rewards()
        rows=env.pop_completed()
        self.assertEqual([r["termination_reason"] for r in rows],["success","collision","timeout"])
        self.assertEqual([r["episode_steps"] for r in rows],[150]*3)
        schedule=base.protocol.schedule_for_version(2)
        labels=[0.,.001,.1,.2,.4,.6,1.]
        completed=[{**r,"success":int(r["grid_index"]%2==0),
                    "initial_occlusion":labels[r["grid_index"]%len(labels)]} for r in schedule]
        with tempfile.TemporaryDirectory() as tmp:
            base.evaluation.aggregate(completed,schedule,Path(tmp),{"spec":base.protocol.ALL_TASKS[TASK].to_dict()})
            with (Path(tmp)/"occlusion_levels.csv").open() as f:coarse=list(csv.DictReader(f))
            with (Path(tmp)/"occlusion_10pct_bins.csv").open() as f:fine=list(csv.DictReader(f))
            self.assertEqual((len(coarse),len(fine)),(5,11))
            self.assertEqual(sum(int(r["trials"]) for r in coarse),2600)
            self.assertEqual(sum(int(r["successes"]) for r in fine),1300)
        groups,_=base.evaluation.occlusion_strata([{"initial_occlusion":0.,"success":1}])
        self.assertIsNone(groups[-1]["success_rate"])
        self.assertIsNone(groups[-1]["wilson95_low"])


if __name__=="__main__":unittest.main(verbosity=2)
