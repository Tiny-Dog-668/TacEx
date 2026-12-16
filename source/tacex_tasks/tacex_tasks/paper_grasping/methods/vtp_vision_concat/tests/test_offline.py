"""CPU checks for original VTP fusion followed by unweighted projected vision."""

from copy import deepcopy
import csv
import json
from pathlib import Path
import pickle
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
from skrl.utils.spaces.torch import flatten_tensorized_space

REPO = next(p for p in Path(__file__).resolve().parents if (p / "scripts/paper_grasping/_bootstrap.py").is_file())
sys.path.insert(0, str(REPO / "source/tacex_tasks/test"))
sys.path.insert(0, str(REPO))
import test_paper_grasping_offline as base

runtime = base.bootstrap.offline_module("runtime")
methods = base.bootstrap.offline_module("methods")
config = methods.get_method("vtp_vision_concat")
VARIANT = config.POLICY_VARIANT
TASK = "TacEx-Paper-VTP-VisionConcat-Downsample32-Drawer-Occlusion-Cuboid-v3"


def actor(variant=VARIANT):
    return base.models.make_actor(*base.spaces(), "cpu",
        runtime.agent_configuration("VTP", variant)["models"]["policy"])


def capture(model, obs):
    values = []
    hook = model.mlp.register_forward_pre_hook(lambda _, inputs: values.append(inputs[0]))
    try:
        result = model.compute({"states": obs})
    finally:
        hook.remove()
    return values[0], result


class VisionConcatTests(unittest.TestCase):
    def test_three_object_registration_and_shared_contract(self):
        specs = [s for s in base.protocol.METHOD_TASKS.values() if s.policy_variant == VARIANT]
        self.assertEqual({s.object_name for s in specs}, {"Cube", "Cuboid", "Cylinder"})
        self.assertEqual(len(specs), 3)
        self.assertEqual((len(base.protocol.CURRENT_TASKS), len(base.protocol.ALL_TASKS)), (123, 177))
        captured = {}
        stubs = {"gymnasium": types.SimpleNamespace(register=lambda **kw: captured.update({kw["id"]: kw})),
                 "isaaclab.utils": types.SimpleNamespace(configclass=lambda cls: cls),
                 "paper_grasping_offline.scene": types.SimpleNamespace(PaperGraspCfg=type("Cfg", (), {}))}
        with patch.dict(sys.modules, stubs):
            for spec in specs:
                config.register_task(spec)
                cfg = pickle.loads(pickle.dumps(captured[spec.task_id]["kwargs"]["env_cfg_entry_point"]()))
                self.assertEqual((cfg.task_id, cfg.object_name, cfg.vision_profile),
                                 (spec.task_id, spec.object_name, "Downsample32"))
                self.assertEqual(cfg.vtp_vision_concat_actor_input_dim, 530)
                self.assertEqual(cfg.vtp_vision_concat_fusion, config.FUSION_EQUATION)
                self.assertFalse({"action_space", "scene", "reach_weight", "success_height"} & vars(type(cfg)).keys())
                self.assertEqual(base.protocol.observation_dims("VTP", 4, VARIANT), base.protocol.OBS_DIMS)
                self.assertEqual(base.protocol.episode_steps(spec.reward_version), 150)
                self.assertEqual(len(base.protocol.evaluation_grid(spec.reward_version)), 1300)
                self.assertTrue(methods.requires_occlusion_predictor(spec))
                self.assertFalse(set(spec.actor_keys) & (set(base.protocol.CRITIC_DIMS) | {"aux_occlusion_gt"}))
        self.assertEqual(config.observation_state(2, "cpu").values.shape, (2, 4, 10, 256))
        self.assertEqual(sum(base.protocol.OBS_DIMS.values()), 10549)
        expected = deepcopy(runtime.agent_configuration("VTP", "vtp_weighted_concat"))
        expected["models"]["policy"].update({"class": config.ACTOR_CLASS_NAME, "policy_variant": VARIANT})
        self.assertEqual(runtime.agent_configuration("VTP", VARIANT), expected)
        with self.assertRaises(ValueError):
            config.task_id(base.protocol.TaskSpec("Cuboid", "VTP", "Full", 4, VARIANT))

    def test_exact_fusion_and_shared_initialization(self):
        torch.manual_seed(43)
        weighted = actor("vtp_weighted_concat").eval()
        torch.manual_seed(43)
        original = actor("default").eval()
        torch.manual_seed(43)
        model = actor().eval()
        self.assertTrue(hasattr(model, "tactile_base_proj"))
        self.assertEqual(model.state_dict().keys(), weighted.state_dict().keys())
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, weighted.state_dict()[key], rtol=0, atol=0)
            if not key.startswith("mlp.0."):
                torch.testing.assert_close(value, original.state_dict()[key], rtol=0, atol=0)
        self.assertEqual(sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in original.parameters()), 65536)
        self.assertEqual(model.mlp[0].in_features, 530)
        # Shapes alone cannot distinguish this method from WeightedConcat.
        # Full checkpoint/task identity rejection is covered below.
        model.load_state_dict(weighted.state_dict(), strict=True)
        obs = base.sample_obs()
        vision = model.vision_proj(obs["third_resnet"])
        for weight in (0., .3, 1.):
            with patch.object(original.alpha_gate, "forward", return_value=torch.full((2, 1), weight)):
                original_fused, _ = capture(original, obs)
            with patch.object(model.alpha_gate, "forward", return_value=torch.full((2, 1), weight)):
                features, (mean, _, _) = capture(model, obs)
            torch.testing.assert_close(features, torch.cat(
                [original_fused[:, :256], vision, obs["proprio_obs"]], -1), rtol=0, atol=0)
            torch.testing.assert_close(features[:, 256:512], vision, rtol=0, atol=0)
            self.assertEqual(mean.shape, (2, 5))

    def test_gradients_and_no_action_label_leakage(self):
        model = actor()
        obs = {key: value.requires_grad_() for key, value in base.sample_obs().items()}
        mean, _, extra = model.compute({"states": obs})
        changed = dict(obs, aux_occlusion_gt=1.-obs["aux_occlusion_gt"])
        for key in base.protocol.CRITIC_DIMS:
            changed[key] = obs[key] + 1000.
        torch.testing.assert_close(model.compute({"states": changed})[0], mean, rtol=0, atol=0)
        (mean.square().sum() + extra["aux_loss"]).backward()
        for module in (model.vision_proj, model.alpha_gate, model.occlusion_head,
                       model.tactile_base_proj, model.tactile_cross_proj, *model.tactile_grus.values()):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None), 0)
        for key in base.protocol.CRITIC_DIMS:
            self.assertIsNone(obs[key].grad)
        model.eval()
        allowed = {key: value.detach() for key, value in obs.items() if key in base.protocol.ALL_TASKS[TASK].actor_keys}
        torch.testing.assert_close(model.compute({"states": allowed})[0], model.compute({"states": obs})[0], rtol=0, atol=0)

    def test_alpha_schema_and_passive_decision_recording(self):
        alpha = base.bootstrap.offline_module("alpha_recording")
        schedule = base.protocol.schedule_for_version()[:1]
        model = actor().eval()
        outputs = model.compute({"states": base.sample_obs(1)})[2]
        diagnostics = alpha.decision_diagnostics(outputs, torch.zeros(1), torch.full((1,), .06))
        metadata = dict(task_id=TASK, spec=base.protocol.ALL_TASKS[TASK].to_dict(),
                        success_definition={"max_episode_steps": 150})
        rng = torch.get_rng_state().clone()
        with tempfile.TemporaryDirectory() as folder:
            recorder = alpha.AlphaRecorder(folder, metadata, schedule, control_dt=1/60)
            try:
                recorder.record(schedule, diagnostics)
                report = recorder.finalize([{**schedule[0], "episode_steps": 1, "success": 0}])
                schema = json.loads((Path(folder)/"alpha_schema.json").read_text())
                self.assertIn("tactile-only", schema["alpha"])
                self.assertIn("direct vision is unweighted", schema["alpha"])
                self.assertEqual(schema["equation"], config.ALPHA_SCHEMA["equation"])
                self.assertEqual(report["frames"], 1)
                with (Path(folder)/"alpha_steps.csv").open() as stream:
                    row = next(csv.DictReader(stream))
                self.assertAlmostEqual(float(row["alpha"]) + float(row["cross_weight"]), 1.)
            finally:
                recorder.close()
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)

    def test_ppo_update_save_restore_and_method_object_isolation(self):
        cfg = deepcopy(runtime.agent_configuration("VTP", VARIANT))
        cfg["agent"].update(rollouts=4, learning_epochs=1, mini_batches=2)
        cfg["agent"]["experiment"].update(write_interval=0, checkpoint_interval=0)
        wrapped = types.SimpleNamespace(observation_space=base.spaces()[0], action_space=base.spaces()[1],
                                        device="cpu", num_envs=2)
        manifest = {"spec": base.protocol.ALL_TASKS[TASK].to_dict()}
        agent = runtime.build_agent(wrapped, cfg, training=True, manifest=manifest)
        agent.init(trainer_cfg={"timesteps": 4})
        agent.set_running_mode("train")
        before = agent.policy.mlp[0].weight.detach().clone()
        for step in range(4):
            obs = flatten_tensorized_space(base.sample_obs())
            with torch.no_grad():
                actions, _, _ = agent.act(obs, step, 4)
            agent.record_transition(obs, actions, torch.ones(2, 1), obs,
                torch.zeros(2, 1, dtype=torch.bool), torch.zeros(2, 1, dtype=torch.bool), {}, step, 4)
            agent.post_interaction(step, 4)
        self.assertFalse(torch.equal(before, agent.policy.mlp[0].weight))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"agent.pt"
            agent.save(str(path))
            restored = runtime.build_agent(wrapped, cfg, training=False, manifest=manifest)
            restored.init(trainer_cfg={"timesteps": 4})
            restored.load(str(path))
            with torch.no_grad():
                torch.testing.assert_close(
                    agent.policy.compute({"states": agent._state_preprocessor(obs, train=False)})[0],
                    restored.policy.compute({"states": restored._state_preprocessor(obs, train=False)})[0], rtol=0, atol=0)
        other = dict(manifest["spec"], policy_variant="vtp_weighted_concat")
        with self.assertRaises(ValueError):
            runtime.build_agent(wrapped, cfg, training=False, manifest={"spec": other})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"params").mkdir(); (root/"checkpoints").mkdir()
            full = dict(version=4, task_id=TASK, spec=manifest["spec"],
                        reward_protocol=base.protocol.REWARD_PROTOCOLS[4], code=base.artifacts.code_identity(), files={})
            base.artifacts.write_json(root/"params/manifest.json", full)
            checkpoint = root/"checkpoints/agent.pt"
            torch.save({"paper_manifest": {"digest": torch.tensor(
                list(bytes.fromhex(base.artifacts.json_hash(full))), dtype=torch.uint8)}}, checkpoint)
            base.artifacts.load_run(checkpoint, TASK)
            for other_task in (base.protocol.TaskSpec("Cube", "VTP", "Downsample32", 4, VARIANT).task_id,
                               base.protocol.TaskSpec("Cuboid", "VTP", "Downsample32", 4, "vtp_weighted_concat").task_id):
                with self.assertRaisesRegex(ValueError, "task/version mismatch"):
                    base.artifacts.load_run(checkpoint, other_task)

    def test_dashboard_three_object_training_commands(self):
        from training_dashboard.catalog import Catalog
        catalog = Catalog(REPO)
        entries = [r for r in catalog.task_options if r["method"] == VARIANT]
        self.assertEqual({r["object"] for r in entries}, {"Cube", "Cuboid", "Cylinder"})
        for row in entries:
            self.assertIn("VisionConcat", row["method_label"])
            defaults = catalog.defaults(row["id"])
            self.assertTrue(defaults["artifacts_ready"])
            metadata = json.loads(Path(defaults["occlusion_predictor"]).with_suffix(".json").read_text())
            self.assertEqual(metadata["object_name"], row["object"])
            base.artifacts.verify_code(metadata["code"])
            command = catalog.command(catalog.validate(defaults))
            self.assertEqual(command[command.index("--task")+1], row["id"])
            self.assertIn("--headless", command)

    def test_exact_migration_rejects_unknown_drift(self):
        compat = base.bootstrap.offline_module("compatibility")
        current = base.artifacts.code_identity()["files"]
        self.assertTrue(compat.equivalent_p_optimization(compat.BEFORE_VTP_VISION_CONCAT, current))
        for field in ("actor.py", "agents/ppo.yaml"):
            changed = dict(current)
            changed[f"source/tacex_tasks/tacex_tasks/paper_grasping/methods/{VARIANT}/{field}"] = "unknown"
            self.assertFalse(compat.equivalent_p_optimization(compat.BEFORE_VTP_VISION_CONCAT, changed))


if __name__ == "__main__":
    unittest.main(verbosity=2)
