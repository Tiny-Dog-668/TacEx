"""Small CPU checks for branch concatenation; never starts Isaac or a GPU."""

from copy import deepcopy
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
import test_paper_grasping_offline as base

runtime = base.bootstrap.offline_module("runtime")
methods = base.bootstrap.offline_module("methods")
config = methods.get_method("vtp_weighted_concat")
VARIANT = config.POLICY_VARIANT
TASK = "TacEx-Paper-VTP-WeightedConcat-Downsample32-Drawer-Occlusion-Cuboid-v3"


def actor():
    return base.models.make_actor(*base.spaces(), "cpu",
        runtime.agent_configuration("VTP", VARIANT)["models"]["policy"])


def capture(model, obs):
    values = []
    handle = model.mlp.register_forward_pre_hook(lambda _, args: values.append(args[0]))
    try:
        result = model.compute({"states": obs})
    finally:
        handle.remove()
    return values[0], result


class WeightedConcatTests(unittest.TestCase):
    def test_registration_observations_and_ppo_contract(self):
        spec = base.protocol.ALL_TASKS[TASK]
        self.assertEqual(spec.policy_variant, VARIANT)
        self.assertEqual(base.protocol.observation_dims("VTP", 4, VARIANT), base.protocol.OBS_DIMS)
        self.assertEqual(sum(base.protocol.OBS_DIMS.values()), 10549)
        self.assertIn("tactile_contact_ratio", spec.actor_keys)
        self.assertEqual(base.protocol.episode_steps(4), 150)
        self.assertEqual(len(base.protocol.evaluation_grid(4)), 1300)
        self.assertTrue(config.SUPPORTS_ALPHA_RECORDING)
        self.assertTrue(methods.requires_occlusion_predictor(spec))
        self.assertEqual(config.observation_state(2, "cpu").values.shape, (2, 4, 10, 256))
        original = deepcopy(runtime.agent_configuration("VTP"))
        expected = deepcopy(original)
        expected["models"]["policy"].update({"class": config.ACTOR_CLASS_NAME, "policy_variant": VARIANT})
        self.assertEqual(runtime.agent_configuration("VTP", VARIANT), expected)
        captured = {}
        stubs = {"gymnasium": types.SimpleNamespace(register=lambda **kw: captured.update(kw)),
                 "isaaclab.utils": types.SimpleNamespace(configclass=lambda cls: cls),
                 "paper_grasping_offline.scene": types.SimpleNamespace(PaperGraspCfg=type("Cfg", (), {}))}
        with patch.dict(sys.modules, stubs):
            config.register_task(spec)
            cfg = pickle.loads(pickle.dumps(captured["kwargs"]["env_cfg_entry_point"]()))
        self.assertEqual(cfg.task_id, TASK)
        self.assertEqual(cfg.vtp_weighted_concat_actor_input_dim, 530)
        self.assertEqual(cfg.vtp_weighted_concat_fusion, config.FUSION_EQUATION)
        self.assertFalse({"action_scale", "reach_weight", "success_height", "scene"} & vars(type(cfg)).keys())

    def test_exact_weighted_branches_and_shared_initialization(self):
        torch.manual_seed(43)
        original = base.models.make_actor(*base.spaces(), "cpu",
            runtime.agent_configuration("VTP")["models"]["policy"]).eval()
        torch.manual_seed(43)
        model = actor().eval()
        reference = original.state_dict()
        for key, value in model.state_dict().items():
            if key != "mlp.0.weight" and key != "mlp.0.bias":
                torch.testing.assert_close(value, reference[key], rtol=0, atol=0)
        self.assertEqual(model.mlp[0].in_features, 530)
        with self.assertRaises(RuntimeError):
            actor().load_state_dict(reference, strict=True)
        obs = base.sample_obs(n=2)
        with patch.object(original.alpha_gate, "forward", return_value=torch.ones(2, 1)):
            pure, _ = capture(original, obs)
        with patch.object(original.alpha_gate, "forward", return_value=torch.zeros(2, 1)):
            cross, _ = capture(original, obs)
        for weight in (0., .3, 1.):
            with patch.object(model.alpha_gate, "forward", return_value=torch.full((2, 1), weight)):
                features, (mean, _, _) = capture(model, obs)
            torch.testing.assert_close(features,
                torch.cat((weight * pure[:, :256], (1. - weight) * cross[:, :256], obs["proprio_obs"]), -1),
                rtol=0, atol=0)
            self.assertEqual(mean.shape, (2, 5))

    def test_gradients_labels_and_privileged_whitelist(self):
        model = actor()
        obs = {key: value.requires_grad_() for key, value in base.sample_obs().items()}
        mean, _, extra = model.compute({"states": obs})
        changed = dict(obs, aux_occlusion_gt=1. - obs["aux_occlusion_gt"])
        for key in base.protocol.CRITIC_DIMS:
            changed[key] = obs[key] + 1000.
        torch.testing.assert_close(model.compute({"states": changed})[0], mean, rtol=0, atol=0)
        (mean.square().sum() + extra["aux_loss"]).backward()
        for module in (model.alpha_gate, model.occlusion_head, model.tactile_base_proj,
                       model.tactile_cross_proj, *model.tactile_grus.values()):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None), 0)
        for key in base.protocol.CRITIC_DIMS:
            self.assertIsNone(obs[key].grad)
        model.eval()
        allowed = {key: value.detach() for key, value in obs.items() if key in base.protocol.ALL_TASKS[TASK].actor_keys}
        expected = model.compute({"states": obs})[0]
        torch.testing.assert_close(model.compute({"states": allowed})[0], expected, rtol=0, atol=0)

    def test_ppo_update_checkpoint_roundtrip_and_method_isolation(self):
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
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "agent.pt"
            agent.save(str(path))
            restored = runtime.build_agent(wrapped, cfg, training=False, manifest=manifest)
            restored.init(trainer_cfg={"timesteps": 4})
            restored.load(str(path))
            with torch.no_grad():
                normalized = agent._state_preprocessor(obs, train=False)
                torch.testing.assert_close(agent.policy.compute({"states": normalized})[0],
                    restored.policy.compute({"states": restored._state_preprocessor(obs, train=False)})[0], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            runtime.build_agent(wrapped, cfg, training=False, manifest={"spec": dict(manifest["spec"], policy_variant="default")})

    def test_exact_source_migration_and_unknown_drift_rejection(self):
        compat = base.bootstrap.offline_module("compatibility")
        current = base.artifacts.code_identity()["files"]
        self.assertTrue(compat.equivalent_p_optimization(compat.BEFORE_VTP_WEIGHTED_CONCAT, current))
        for path in ("methods/vtp_weighted_concat/actor.py", "methods/vtp_weighted_concat/agents/ppo.yaml", "fusion.py"):
            changed = dict(current)
            changed["source/tacex_tasks/tacex_tasks/paper_grasping/" + path] = "unknown"
            self.assertFalse(compat.equivalent_p_optimization(compat.BEFORE_VTP_WEIGHTED_CONCAT, changed))
        retained = rejected = 0
        # Compare against the immediate pre-extension registry. The original
        # pre-WeightedConcat snapshot predates valid three-object training runs.
        before_extension = compat.BEFORE_VTP_VISION_CONCAT
        for manifest in (REPO / "logs/paper_grasping/training").glob("*/*/params/manifest.json"):
            previous = json.loads(manifest.read_text())["code"]["files"]
            if previous == current:
                continue  # New artifacts do not belong to the pre-extension cohort.
            accepted_before = (previous == before_extension or
                               compat.equivalent_p_optimization(previous, before_extension))
            accepted_after = compat.equivalent_p_optimization(previous, current)
            self.assertEqual(accepted_after, accepted_before, str(manifest))
            retained += int(accepted_before)
            rejected += int(not accepted_before)
        if retained or rejected:
            print(f"Existing source identities: {retained} retained, {rejected} already rejected (unchanged)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
