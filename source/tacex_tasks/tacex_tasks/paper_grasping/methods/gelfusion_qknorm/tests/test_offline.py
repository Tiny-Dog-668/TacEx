"""CPU contracts and regression tests for the bounded-attention experiment."""

from copy import deepcopy
import math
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

config = base.bootstrap.offline_module("methods.gelfusion_qknorm.config")
runtime = base.bootstrap.offline_module("runtime")
TASK = "TacEx-Paper-GelFusion-QKNorm-Downsample32-Drawer-Occlusion-Cuboid-v3"
DIMS = base.protocol.observation_dims("VTP", 4, config.POLICY_VARIANT)


class OfflineConfig(types.SimpleNamespace):
    def to_dict(self):
        return vars(self)


class EncoderArtifactStub:
    def save(self, path):
        torch.save({"test_encoder": torch.tensor([1.])}, path)


class QKNormTests(unittest.TestCase):
    def make_actor(self):
        torch.manual_seed(19)
        spaces = base.spaces(DIMS)
        actor = base.models.make_actor(*spaces, "cpu",
            runtime.agent_configuration("VTP", config.POLICY_VARIANT)["models"]["policy"])
        return actor, base.sample_obs(n=4, dims=DIMS)

    def test_specs_factory_and_unchanged_training_contract(self):
        specs = [s for s in base.protocol.METHOD_TASKS.values() if s.policy_variant == config.POLICY_VARIANT]
        self.assertEqual((len(specs), len(base.protocol.ALL_TASKS), sum(DIMS.values())), (6, 159, 2616))
        self.assertIn(TASK, base.protocol.ALL_TASKS)
        self.assertEqual(DIMS, base.protocol.observation_dims("VTP", 4, "gelfusion"))
        new = runtime.agent_configuration("VTP", config.POLICY_VARIANT)
        old = runtime.agent_configuration("VTP", "gelfusion")
        self.assertEqual(new["agent"], old["agent"])
        self.assertEqual(new["models"]["value"], old["models"]["value"])
        self.assertEqual(new["trainer"], old["trainer"])
        self.assertFalse(base.bootstrap.offline_module("methods").requires_occlusion_predictor(
            types.SimpleNamespace(modality="VTP", policy_variant=config.POLICY_VARIANT)))
        actor, _ = self.make_actor()
        torch.manual_seed(19)
        baseline = base.models.make_actor(*base.spaces(DIMS), "cpu", old["models"]["policy"])
        self.assertEqual(type(actor).__name__, config.ACTOR_CLASS_NAME)
        self.assertEqual(list(actor.state_dict()), list(baseline.state_dict()))
        for key, value in actor.state_dict().items():
            torch.testing.assert_close(value, baseline.state_dict()[key], rtol=0, atol=0)
        for key, value in (("qk_scale", 8.), ("qk_epsilon", 0.)):
            wrong = deepcopy(new["models"]["policy"]); wrong[key] = value
            with self.assertRaises(ValueError):
                base.models.make_actor(*base.spaces(DIMS), "cpu", wrong)

    def test_actual_registration_uses_separate_pickleable_configuration(self):
        specs = [s for s in base.protocol.METHOD_TASKS.values() if s.policy_variant == config.POLICY_VARIANT]
        stubs = {"isaaclab.utils": types.SimpleNamespace(configclass=lambda cls: cls),
                 "paper_grasping_offline.scene": types.SimpleNamespace(PaperGraspCfg=type("Stub", (), {}))}
        with patch.dict(sys.modules, stubs), patch("gymnasium.register") as register:
            registration = base.bootstrap.offline_module("methods.gelfusion_qknorm.registration")
            for spec in specs:
                registration.register_task(spec)
        self.assertEqual(register.call_count, 6)
        for call in register.call_args_list:
            kwargs = call.kwargs
            cls = kwargs["kwargs"]["env_cfg_entry_point"]
            self.assertEqual(cls.task_id, kwargs["id"])
            self.assertEqual(cls.policy_variant, config.POLICY_VARIANT)
            self.assertIs(getattr(registration, cls.__name__), cls)
            self.assertEqual(cls.__module__, registration.__name__)

    def test_scale_invariance_of_actual_qk_projections(self):
        actor, obs = self.make_actor()
        expected, _, extra = actor.compute({"states": obs})
        original = deepcopy(actor.state_dict())
        for factor in (.001, 1000.):
            actor.load_state_dict(original)
            with torch.no_grad():
                actor.attention.in_proj_weight[:512].mul_(factor)
                actor.attention.in_proj_bias[:512].mul_(factor)
            actual, _, outputs = actor.compute({"states": obs})
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(outputs["gelfusion_attention_weights"],
                extra["gelfusion_attention_weights"], rtol=1e-5, atol=1e-6)

    def test_per_head_normalization_and_exact_worst_case_bound(self):
        actor, _ = self.make_actor()
        with torch.no_grad():
            actor.attention.in_proj_weight.copy_(torch.eye(256).repeat(3, 1))
            actor.attention.in_proj_bias.zero_()
        vision = torch.ones(1, 256)
        context = -torch.ones(1, 5, 256); context[:, 0] = vision
        _, weights, scores, _, _ = actor._attend(vision, context)
        torch.testing.assert_close(scores[..., 0], torch.full((1, 4, 1), 2.))
        torch.testing.assert_close(scores[..., 1:], torch.full((1, 4, 1, 4), -2.))
        maximum = 1. / (1. + 4. * math.exp(-4.))
        self.assertAlmostEqual(float(weights.max()), maximum, places=6)
        with torch.no_grad():
            actor.attention.in_proj_weight[:512].mul_(10000.)
        _, new_weights, new_scores, _, _ = actor._attend(vision, context)
        torch.testing.assert_close(new_weights, weights)
        self.assertLessEqual(float(new_scores.abs().max()), 2. + 1e-6)

    def test_zero_vectors_finite_and_uniform(self):
        actor, obs = self.make_actor()
        with torch.no_grad():
            actor.attention.in_proj_weight[:512].zero_()
            actor.attention.in_proj_bias[:512].zero_()
        mean, _, extra = actor.compute({"states": obs})
        torch.testing.assert_close(extra["gelfusion_attention_weights"], torch.full((4, 4, 1, 5), .2))
        self.assertTrue(torch.isfinite(mean).all())
        mean.square().mean().backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in actor.parameters()))

    def test_gradients_and_privileged_state_isolation(self):
        actor, obs = self.make_actor()
        expected, _, extra = actor.compute({"states": obs})
        changed = deepcopy(obs)
        for key in base.protocol.CRITIC_DIMS:
            changed[key] = torch.randn_like(changed[key]) * 1e4
        changed["aux_occlusion_gt"] = torch.ones(4, 1)
        torch.testing.assert_close(actor.compute({"states": changed})[0], expected, rtol=0, atol=0)
        expected.square().mean().backward()
        for module in (actor.vision_proj, actor.tactile_proj, actor.attention, actor.mlp, actor.mu):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None), 0.)
        self.assertGreater(float(actor.attention.in_proj_weight.grad[:256].abs().sum()), 0.)
        self.assertGreater(float(actor.attention.in_proj_weight.grad[256:512].abs().sum()), 0.)
        self.assertTrue(all(not x.requires_grad and torch.isfinite(x) for x in extra["policy_metrics"].values()))

    def test_shared_history_partial_reset_and_duplicate_reads(self):
        history = config.observation_state(2, "cpu")
        v, t, images = torch.ones(2, 256), torch.ones(2, 4, 256), torch.zeros(2, 4, 3, 2, 2)
        history.update(v, t, images, 0)
        snapshot = history.update(v * 2, t * 2, images + .1, 1)
        history.reset([0])
        after = history.update(v * 3, t * 3, images + .2, 1)
        torch.testing.assert_close(after[config.VISION_KEY][0], torch.full((512,), 3.))
        torch.testing.assert_close(after[config.VISION_KEY][1], snapshot[config.VISION_KEY][1])
        self.assertFalse(after[config.DYNAMIC_KEY][0].any())
        repeated = history.update(v * 9, t * 9, images, 1)
        for key in after:
            torch.testing.assert_close(after[key], repeated[key], rtol=0, atol=0)

    def test_real_ppo_update_restore_and_metrics_without_auxiliary_loss(self):
        from skrl.utils.spaces.torch import flatten_tensorized_space
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        wrapped = types.SimpleNamespace(observation_space=base.spaces(DIMS)[0],
            action_space=base.spaces(DIMS)[1], device="cpu", num_envs=2)
        configuration = runtime.agent_configuration("VTP", config.POLICY_VARIANT)
        configuration["agent"].update(rollouts=4, learning_epochs=1, mini_batches=2)
        configuration["agent"]["experiment"].update(write_interval=1000, checkpoint_interval=0)
        manifest = {"spec": base.protocol.ALL_TASKS[TASK].to_dict()}
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            agent = runtime.build_agent(wrapped, configuration, training=True, run_dir=run, manifest=manifest)
            agent.init(trainer_cfg={"timesteps": 4}); agent.set_running_mode("train")
            before = agent.policy.attention.in_proj_weight.detach().clone()
            for step in range(4):
                obs = flatten_tensorized_space(base.sample_obs(n=2, dims=DIMS))
                with torch.no_grad():
                    actions, _, _ = agent.act(obs, step, 4)
                agent.record_transition(obs, actions, torch.ones(2, 1), obs,
                    torch.zeros(2, 1, dtype=torch.bool), torch.zeros(2, 1, dtype=torch.bool), {}, step, 4)
                agent.post_interaction(step, 4)
            self.assertFalse(torch.equal(before, agent.policy.attention.in_proj_weight))
            agent.writer.flush()
            events = EventAccumulator(str(run)); events.Reload()
            self.assertIn("Policy / qknorm_entropy", events.Tags()["scalars"])
            self.assertNotIn("Loss / Aux loss", events.Tags()["scalars"])
            self.assertEqual(events.Scalars("Policy / qknorm_saturation_99")[-1].value, 0.)
            checkpoint = Path(directory) / "agent.pt"; agent.save(str(checkpoint))
            restored = runtime.build_agent(wrapped, configuration, training=False, manifest=manifest)
            restored.init(trainer_cfg={"timesteps": 4}); restored.load(str(checkpoint))
            with torch.no_grad():
                expected = agent.policy.compute({"states": agent._state_preprocessor(obs)})[0]
                actual = restored.policy.compute({"states": restored._state_preprocessor(obs)})[0]
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
            self.assertEqual(int(restored.paper_identity.completed_steps), 4)
            agent.writer.close()

    def test_run_restore_and_cross_method_rejection(self):
        cfg = OfflineConfig(task_id=TASK, modality="VTP", policy_variant=config.POLICY_VARIANT,
            reward_version=4, object_name="Cuboid", seed=42, scene=types.SimpleNamespace(num_envs=2),
            occlusion_predictor="", encoder_artifact="", robot_joint_pos_noise=.03,
            robot_joint_vel_noise=.1, action_noise_scale=.01)
        env = types.SimpleNamespace(cfg=cfg, encoders=EncoderArtifactStub(), scene_hash="scene",
                                    scene_identity={}, perception_execution={})
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            manifest = runtime.save_run(env, runtime.agent_configuration("VTP", config.POLICY_VARIANT), run, ["test"], 4)
            (run / "checkpoints").mkdir(); checkpoint = run / "checkpoints/agent_4.pt"
            digest = torch.tensor(list(bytes.fromhex(base.artifacts.json_hash(manifest))), dtype=torch.uint8)
            torch.save({"paper_manifest": {"digest": digest}}, checkpoint)
            restored, configuration, _ = runtime.restored_cfg(TASK, checkpoint, evaluation=True, num_envs=2)
            self.assertEqual(restored.occlusion_predictor, "")
            self.assertEqual(configuration["models"]["policy"]["qk_scale"], 2.)
            with self.assertRaisesRegex(ValueError, "task/version mismatch"):
                base.artifacts.load_run(checkpoint, TASK.replace("-QKNorm", ""))

    def test_exact_legacy_migration_and_unknown_drift_rejection(self):
        compatibility = base.bootstrap.offline_module("compatibility")
        files = base.artifacts.code_identity()["files"]
        self.assertIn("source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion_qknorm/agents/ppo.yaml", files)
        self.assertFalse(any("/tests/" in path for path in files))
        for old in (compatibility.BEFORE_GELFUSION_QKNORM, compatibility.BEFORE_RELIABILITY,
                    compatibility.BEFORE_VT_LEGACY):
            self.assertTrue(compatibility.equivalent_p_optimization(old, files))
        changed = dict(files)
        changed["source/tacex_tasks/tacex_tasks/paper_grasping/methods/gelfusion_qknorm/actor.py"] = "unknown"
        self.assertFalse(compatibility.equivalent_p_optimization(compatibility.BEFORE_GELFUSION_QKNORM, changed))


if __name__ == "__main__":
    unittest.main()
