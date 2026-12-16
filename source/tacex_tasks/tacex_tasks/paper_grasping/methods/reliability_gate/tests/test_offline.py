"""Small CPU checks for both reliability methods; no Isaac/GPU imports."""

from copy import deepcopy
import json
from pathlib import Path
import pickle
import sys
import tempfile
import types
import unittest
from unittest.mock import patch, Mock

import torch

REPO = next(p for p in Path(__file__).resolve().parents if (p / "scripts/paper_grasping/_bootstrap.py").is_file())
sys.path.insert(0, str(REPO / "source/tacex_tasks/test"))
import test_paper_grasping_offline as base

runtime = base.bootstrap.offline_module("runtime")
methods = base.bootstrap.offline_module("methods")
state = base.bootstrap.offline_module("methods.reliability_gate.observations")
alpha_recording = base.bootstrap.offline_module("alpha_recording")
VARIANTS = ("reliability_gate", "reliability_cross")


def dims(variant):
    return base.protocol.observation_dims("VTP", 4, variant)


def sample(variant, n=3):
    obs = base.sample_obs(n, dims(variant))
    obs["tactile_contact_ratio"][:] = .02
    return obs


def actor(variant):
    return base.models.make_actor(*base.spaces(dims(variant)), "cpu",
                                 runtime.agent_configuration("VTP", variant)["models"]["policy"])


def depth(n=2):
    return dict(depth_mm=torch.full((n, 4, 10, 10), 34., dtype=torch.float64),
                surface_mm=[28.5]*4, gel_mm=[4.5]*4)


class OfflineConfig(types.SimpleNamespace):
    def to_dict(self):
        return vars(self)


class EncoderStub:
    def save(self, path):
        torch.save({"test": torch.ones(1)}, path)


class ReliabilityTests(unittest.TestCase):
    def test_tasks_dimensions_factory_and_common_training(self):
        for variant, count in zip(VARIANTS, (10549, 23093)):
            with self.subTest(variant=variant):
                specs = [s for s in base.protocol.METHOD_TASKS.values() if s.policy_variant == variant]
                self.assertEqual(len(specs), 6)
                self.assertEqual(sum(dims(variant).values()), count)
                method = methods.get_method(variant)
                self.assertTrue(methods.requires_occlusion_predictor(types.SimpleNamespace(modality="VTP", policy_variant=variant)))
                self.assertEqual(type(actor(variant)).__name__, method.ACTOR_CLASS_NAME)
                config = runtime.agent_configuration("VTP", variant)
                self.assertEqual(config["agent"], runtime.agent_configuration("VTP")["agent"])
                self.assertEqual(config["models"]["value"], {"class": "PaperCritic"})
                self.assertEqual(config["trainer"]["timesteps"], 200000)
                for spec in specs:
                    self.assertEqual(base.protocol.episode_steps(spec.reward_version), 150)
                    self.assertEqual(base.protocol.training_bounds(spec.reward_version), (.515, .640, -.1192, .1326))
                    self.assertEqual(len(base.protocol.evaluation_grid(spec.reward_version)), 1300)
                    self.assertEqual(set(spec.actor_keys), set(dims(variant))-set(base.protocol.CRITIC_DIMS)-{"aux_occlusion_gt"})
        self.assertEqual((len(base.protocol.METHOD_TASKS), len(base.protocol.ALL_TASKS)), (87, 159))

    def test_registration_configuration_roundtrip(self):
        captured = {}
        stubs = {"gymnasium": types.SimpleNamespace(register=lambda **kw: captured.update({kw["id"]: kw})),
                 "isaaclab.utils": types.SimpleNamespace(configclass=lambda cls: cls),
                 "paper_grasping_offline.scene": types.SimpleNamespace(PaperGraspCfg=type("Cfg", (), {}))}
        with patch.dict(sys.modules, stubs):
            for spec in base.protocol.METHOD_TASKS.values():
                if spec.policy_variant in VARIANTS:
                    methods.get_method(spec.policy_variant).register_task(spec)
            self.assertEqual(len(captured), 12)
            for task, entry in captured.items():
                cfg = pickle.loads(pickle.dumps(entry["kwargs"]["env_cfg_entry_point"]()))
                self.assertEqual(cfg.task_id, task)
                self.assertEqual(cfg.reliability_history_frames, 10)
                self.assertEqual(cfg.reliability_indentation_threshold_mm, .05)
                self.assertEqual(cfg.reliability_contact_area_threshold, .01)
                self.assertIn("softplus", cfg.reliability_gate_equation)

    def test_label_privileged_whitelist_auxiliary_loss_and_inference(self):
        for variant in VARIANTS:
            a = actor(variant)
            obs = sample(variant)
            obs["aux_occlusion_gt"].zero_()
            expected, _, extra = a.compute({"states": obs})
            changed = dict(obs)
            for k in base.protocol.CRITIC_DIMS:
                changed[k] = torch.randn_like(obs[k])*1e6
            changed["aux_occlusion_gt"] = torch.full_like(obs["aux_occlusion_gt"], .5)
            changed["object_truth"] = torch.randn(3, 20)
            actual, _, extra2 = a.compute({"states": changed})
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertFalse(torch.equal(extra["aux_loss"], extra2["aux_loss"]))
            a.eval()
            inference = {k: obs[k] for k in base.protocol.ALL_TASKS[next(s.task_id for s in base.protocol.METHOD_TASKS.values()
                         if s.policy_variant == variant)].actor_keys}
            torch.testing.assert_close(a.compute({"states": inference})[0], expected, rtol=0, atol=0)
            a.train()
            with self.assertRaisesRegex(ValueError, "requires occlusion"):
                a.compute({"states": inference})

    def test_gate_contact_constraint_monotonicity_and_gradients(self):
        for variant in VARIANTS:
            a = actor(variant)
            tactile, proprio, areas = torch.randn(5, 256), torch.randn(5, 18), torch.full((5, 4), .02)
            lo, confidence, _ = a.gate(torch.zeros(5, 1), tactile, proprio, areas)
            hi, _, _ = a.gate(torch.ones(5, 1), tactile, proprio, areas)
            self.assertTrue((hi > lo).all())
            self.assertTrue(((hi >= 0) & (hi <= confidence)).all())
            unavailable, _, mask = a.gate(torch.ones(5, 1), tactile, proprio, areas*0)
            self.assertFalse(unavailable.any()); self.assertFalse(mask.any())
            boundary = areas*0; boundary[:, 3] = .01
            self.assertTrue(a.gate(torch.ones(5, 1), tactile, proprio, boundary)[2].all())
            obs = sample(variant)
            mu, _, extra = a.compute({"states": obs})
            (mu.square().sum()+extra["aux_loss"]).backward()
            for module in (a.tactile_grus, a.vision_proj, a.touch_confidence, a.occlusion_head):
                self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None), 0.)
            self.assertGreater(float(a.gate_slope.grad.abs().sum()), 0.)

    def test_no_contact_removes_touch_path_and_alpha_one_removes_visual_paths(self):
        for variant in VARIANTS:
            a = actor(variant).eval()
            obs = sample(variant); obs["tactile_contact_ratio"].zero_()
            expected = a.compute({"states": obs})[0]
            altered = dict(obs)
            for key in base.protocol.TACTILE_KEYS:
                altered[key] = torch.randn_like(obs[key])*100
            if variant == "reliability_cross":
                altered["vision_spatial"] = torch.randn_like(obs["vision_spatial"])*100
            torch.testing.assert_close(a.compute({"states": altered})[0], expected, rtol=0, atol=0)
            def force_tactile(o, t, p, areas):
                one = torch.ones_like(o)
                return one, one, one
            with patch.object(a, "gate", side_effect=force_tactile):
                expected = a.compute({"states": obs})[0]
                altered = dict(obs); altered["third_resnet"] = torch.randn_like(obs["third_resnet"])*100
                if variant == "reliability_cross":
                    altered["vision_spatial"] = torch.randn_like(obs["vision_spatial"])*100
                torch.testing.assert_close(a.compute({"states": altered})[0], expected, rtol=0, atol=0)

    def test_attention_normalizes_changes_with_queries_and_receives_gradients(self):
        a = actor("reliability_cross")
        obs = sample("reliability_cross")
        mu, _, extra = a.compute({"states": obs})
        weights = extra["reliability_attention_weights"]
        self.assertEqual(weights.shape, (3, 4, 4, 49))
        torch.testing.assert_close(weights.sum(-1), torch.ones(3, 4, 4))
        changed = dict(obs)
        for key in base.protocol.TACTILE_KEYS:
            changed[key] = torch.randn_like(obs[key])*5
        new_weights = a.compute({"states": changed})[2]["reliability_attention_weights"]
        self.assertGreater(float((new_weights-weights).abs().max()), 1e-6)
        mu.square().sum().backward()
        self.assertGreater(float(a.attention.in_proj_weight.grad[:256].abs().sum()), 0.)
        self.assertGreater(float(a.attention.in_proj_weight.grad[256:512].abs().sum()), 0.)
        self.assertGreater(float(a.position_embed.grad.abs().sum()), 0.)

    def test_depth_units_boundary_and_invalid_measurements(self):
        d = depth(); d["depth_mm"][0, 2, 0, 0] = 28.4
        _, ratios = state.contact_gate(**d)
        self.assertAlmostEqual(float(ratios[0, 2]), .01)
        d["depth_mm"][0, 2, 0, 0] = 28.5-.049
        self.assertFalse(state.contact_gate(**d)[0].any())
        # A binary-exact threshold tests strict > without decimal subtraction
        # roundoff making 28.5-(28.5-.05) slightly larger than .05.
        d["indentation_threshold_mm"] = .125
        d["depth_mm"][0, 2, 0, 0] = 28.375
        self.assertFalse(state.contact_gate(**d)[0].any())
        for invalid in (float('nan'), float('inf'), -1.):
            bad = depth(); bad["depth_mm"][0, 0, 0, 0] = invalid
            with self.assertRaises(ValueError): state.contact_gate(**bad)

    def test_history_old_to_new_repeat_reset_warmup_and_snapshots(self):
        for spatial in (False, True):
            cache = state.ReliabilityObservations(2, "cpu", spatial=spatial)
            v = torch.ones((2, 49, 256) if spatial else (2, 256)); t = torch.ones(2, 4, 256)
            first = cache.update(v, t, None, 7, **depth())
            repeat = cache.update(v+10, t+10, None, 7, **depth())
            for key in first: torch.testing.assert_close(first[key], repeat[key], rtol=0, atol=0)
            next_obs = cache.update(v+1, t+1, None, 8, **depth())
            history = next_obs[base.protocol.TACTILE_KEYS[0]].reshape(2, 10, 256)
            self.assertTrue((history[:, :-1] == 1).all()); self.assertTrue((history[:, -1] == 2).all())
            cache.reset([0]); partial = cache.update(v+3, t+3, None, 8, **depth())
            self.assertTrue((partial[base.protocol.TACTILE_KEYS[0]][0] == 4).all())
            torch.testing.assert_close(partial[base.protocol.TACTILE_KEYS[0]][1], next_obs[base.protocol.TACTILE_KEYS[0]][1])
            self.assertTrue((first["third_resnet"] == 1).all())
            env = types.SimpleNamespace(cfg=types.SimpleNamespace(policy_variant=VARIANTS[int(spatial)]),
                common_step_counter=8, episode_length_buf=torch.tensor([0, 4]), history=cache, physics_dt=1/60,
                sim=types.SimpleNamespace(has_rtx_sensors=lambda: True, render=lambda: None),
                scene=types.SimpleNamespace(update=lambda **kw: None))
            env.unwrapped = env
            env._get_observations = lambda: {"policy": cache.update(v+5, t+5, None, 8, **depth())}
            runtime.warmup(env)
            self.assertEqual(cache.values[:, 0, -1, 0].tolist(), [6., 2.])

    def test_raw_contact_and_label_scaling(self):
        from skrl.utils.spaces.torch import flatten_tensorized_space, unflatten_tensorized_space
        for variant in VARIANTS:
            space, _ = base.spaces(dims(variant)); obs = sample(variant)
            scaler = base.models.PaperStateScaler(space, device="cpu")
            result = unflatten_tensorized_space(space, scaler(flatten_tensorized_space(obs), train=True))
            for key in ("aux_occlusion_gt", "tactile_contact_ratio"):
                torch.testing.assert_close(result[key], obs[key], rtol=0, atol=0)

    def test_actual_environment_dispatch_and_once_per_step_cache(self):
        for variant in VARIANTS:
            env = object.__new__(base.environment_class_without_isaac()); n=2
            env.device, env.num_envs, env.common_step_counter = "cpu", n, 0
            env.cfg = types.SimpleNamespace(modality="VTP", reward_version=4, policy_variant=variant,
                vision_profile="Full", observation_space=dims(variant),
                reliability_indentation_threshold_mm=.05, reliability_contact_area_threshold=.01)
            env.history = methods.get_method(variant).observation_state(n, "cpu")
            spatial = variant == "reliability_cross"
            encoder = Mock(return_value=(torch.ones(n,256), torch.ones(n,4,256)))
            encoder.forward_spatial = Mock(return_value=(torch.ones(n,49,256), torch.ones(n,4,256)))
            env.encoders = encoder
            env._touch = Mock(return_value=(torch.zeros(n,4,3,2,2), torch.zeros(n,4)))
            env.third_person_camera = types.SimpleNamespace(data=types.SimpleNamespace(output={"rgb":torch.zeros(n,2,2,3)}))
            env._rgb = lambda raw,h,w: torch.zeros(n,3,h,w)
            for name in base.protocol.SENSORS:
                setattr(env, f"gsmini_{name}", types.SimpleNamespace(
                    data=types.SimpleNamespace(output={"height_map":torch.full((n,10,10),34.)}),
                    cfg=types.SimpleNamespace(sensor_camera_cfg=types.SimpleNamespace(resolution=(10,10)),
                        optical_sim_cfg=types.SimpleNamespace(gelpad_height=.0045,gelpad_to_camera_min_distance=.024))))
            env._feature_step, env._features, env._previous_tcp = -1, None, None
            env._previous_tcp_valid = torch.zeros(n,dtype=torch.bool); env._tcp_world = lambda:torch.zeros(n,3)
            env._body_idx = 0
            env.predictor = Mock(return_value=torch.full((n,1),.8))
            env._robot = types.SimpleNamespace(data=types.SimpleNamespace(joint_pos=torch.rand(n,9),joint_vel=torch.rand(n,9),
                body_link_pos_w=torch.rand(n,9,3),body_link_quat_w=torch.rand(n,9,4),
                body_link_lin_vel_w=torch.rand(n,9,3),body_link_ang_vel_w=torch.rand(n,9,3)))
            env._can = types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=torch.rand(n,3),root_quat_w=torch.rand(n,4),
                root_lin_vel_w=torch.rand(n,3),root_ang_vel_w=torch.rand(n,3)))
            env.scene = types.SimpleNamespace(env_origins=torch.zeros(n,3))
            first = env._get_observations()["policy"]; repeat = env._get_observations()["policy"]
            self.assertEqual(encoder.call_count, int(not spatial))
            self.assertEqual(encoder.forward_spatial.call_count, int(spatial))
            self.assertEqual(env._touch.call_count,1)
            self.assertTrue((first["aux_occlusion_gt"] == .8).all())
            for key,dim in dims(variant).items():
                self.assertEqual(first[key].shape,(n,dim))
                torch.testing.assert_close(first[key],repeat[key],rtol=0,atol=0)
            methods.get_method(variant).validate_observations(env,first)
            env.gsmini_left.data.output["height_map"] = None
            with self.assertRaisesRegex(ValueError,"millimetres"):
                state.depth_measurements(env)

    def test_cpu_ppo_update_and_checkpoint_restore_both_methods(self):
        from skrl.utils.spaces.torch import flatten_tensorized_space
        for variant in VARIANTS:
            obs_space, action_space = base.spaces(dims(variant))
            env = types.SimpleNamespace(observation_space=obs_space, action_space=action_space, device="cpu", num_envs=2)
            cfg = runtime.agent_configuration("VTP", variant)
            cfg["agent"].update(rollouts=4, learning_epochs=1, mini_batches=2)
            cfg["agent"]["experiment"].update(write_interval=0, checkpoint_interval=0)
            manifest = {"spec": next(s.to_dict() for s in base.protocol.METHOD_TASKS.values() if s.policy_variant == variant)}
            agent = runtime.build_agent(env, cfg, training=True, manifest=manifest)
            agent.init(trainer_cfg={"timesteps": 4}); agent.set_running_mode("train")
            before = agent.policy.touch_confidence[0].weight.detach().clone()
            for step in range(4):
                obs = flatten_tensorized_space(sample(variant, 2))
                with torch.no_grad(): actions, _, _ = agent.act(obs, step, 4)
                agent.record_transition(obs, actions, torch.ones(2, 1), obs, torch.zeros(2, 1, dtype=torch.bool),
                                        torch.zeros(2, 1, dtype=torch.bool), {}, step, 4)
                agent.post_interaction(step, 4)
            self.assertFalse(torch.equal(before, agent.policy.touch_confidence[0].weight))
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/"agent.pt"; agent.save(str(path))
                restored = runtime.build_agent(env, cfg, training=False, manifest=manifest)
                restored.init(trainer_cfg={"timesteps": 4}); restored.load(str(path))
                agent.policy.eval(); restored.policy.eval()
                with torch.no_grad():
                    expected = agent.policy.compute({"states": agent._state_preprocessor(obs, train=False)})[0]
                    actual = restored.policy.compute({"states": restored._state_preprocessor(obs, train=False)})[0]
                torch.testing.assert_close(expected, actual, rtol=0, atol=0)
                for p in restored.policy.parameters(): self.assertTrue(torch.isfinite(p).all())

    def test_predictor_save_restore_cross_method_rejection_and_alpha_schema(self):
        for variant in VARIANTS:
            spec = next(s for s in base.protocol.METHOD_TASKS.values() if s.policy_variant == variant)
            cfg = OfflineConfig(task_id=spec.task_id, modality="VTP", policy_variant=variant, reward_version=4,
                seed=42, scene=types.SimpleNamespace(num_envs=2), occlusion_predictor="", encoder_artifact="")
            env = types.SimpleNamespace(cfg=cfg, encoders=EncoderStub(), scene_hash="scene", scene_identity={}, perception_execution={})
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp); predictor=root/"predictor.pt"; predictor.write_bytes(b"predictor stub")
                cfg.occlusion_predictor = str(predictor)
                run=root/"run"; manifest=runtime.save_run(env, runtime.agent_configuration("VTP", variant), run, ["test"], 200000)
                self.assertIn("params/occlusion_predictor.pt", manifest["files"])
                (run/"checkpoints").mkdir(); checkpoint=run/"checkpoints/agent_200000.pt"
                digest=torch.tensor(list(bytes.fromhex(base.artifacts.json_hash(manifest))), dtype=torch.uint8)
                torch.save({"paper_manifest": {"digest": digest}}, checkpoint)
                restored, _, _ = runtime.restored_cfg(spec.task_id, checkpoint, evaluation=True)
                self.assertEqual(Path(restored.occlusion_predictor), run/"params/occlusion_predictor.pt")
                other = next(s for s in base.protocol.METHOD_TASKS.values() if s.policy_variant in VARIANTS and s.policy_variant != variant)
                with self.assertRaises(ValueError): base.artifacts.load_run(checkpoint, other.task_id)
                output=root/"alpha"; output.mkdir()
                recorder=alpha_recording.AlphaRecorder(output, {"spec": spec.to_dict()}, base.protocol.schedule_for_version()[:1], control_dt=1/60)
                recorder.close()
                schema=json.loads((output/"alpha_schema.json").read_text())
                self.assertIn("depth", schema["contact"]); self.assertIn("visual", schema["alpha"])
            with self.assertRaises(FileNotFoundError): base.occlusion.XYOcclusion.load("", "scene", "Cuboid", "cpu")

    def test_exact_source_migration_and_unknown_drift_rejection(self):
        compatibility = base.bootstrap.offline_module("compatibility")
        files = base.artifacts.code_identity()["files"]
        self.assertTrue(compatibility.equivalent_p_optimization(compatibility.BEFORE_RELIABILITY, files))
        for old in (compatibility.BEFORE_VT_LEGACY, compatibility.BEFORE_ALPHA_RECORDING, compatibility.BEFORE_VTP_CONCAT):
            self.assertTrue(compatibility.equivalent_p_optimization(old, files))
        wrong=dict(files); wrong["source/tacex_tasks/tacex_tasks/paper_grasping/methods/reliability_gate/actor.py"]="unknown"
        self.assertFalse(compatibility.equivalent_p_optimization(compatibility.BEFORE_RELIABILITY, wrong))


if __name__ == "__main__":
    unittest.main(verbosity=2)
