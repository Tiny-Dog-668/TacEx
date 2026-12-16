"""CPU checks for original-VTP no-alpha and no-GRU ablations."""

from copy import deepcopy
from pathlib import Path
import pickle
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import torch
from skrl.utils.spaces.torch import flatten_tensorized_space

REPO = next(p for p in Path(__file__).resolve().parents if (p / "scripts/paper_grasping/_bootstrap.py").is_file())
sys.path.insert(0, str(REPO / "source/tacex_tasks/test"))
import test_paper_grasping_offline as base

runtime = base.bootstrap.offline_module("runtime")
methods = base.bootstrap.offline_module("methods")
VARIANTS = ("vtp_noalpha", "vtp_nogru")
TASKS = {v: next(s.task_id for s in base.protocol.METHOD_TASKS.values()
                 if s.policy_variant == v) for v in VARIANTS}


def dims(variant):
    return base.protocol.observation_dims("VTP", 4, variant)


def actor(variant):
    return base.models.make_actor(*base.spaces(dims(variant)), "cpu",
        runtime.agent_configuration("VTP", variant)["models"]["policy"])


def capture_features(model, obs):
    captured = []
    handle = model.mlp.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
    try:
        result = model.compute({"states": obs})
    finally:
        handle.remove()
    return captured[0], result


class AblationTests(unittest.TestCase):
    def test_two_registered_tasks_have_shared_ppo_and_no_physics_override(self):
        captured = {}
        stubs = {"gymnasium": types.SimpleNamespace(register=lambda **kw: captured.update({kw["id"]: kw})),
                 "isaaclab.utils": types.SimpleNamespace(configclass=lambda cls: cls),
                 "paper_grasping_offline.scene": types.SimpleNamespace(PaperGraspCfg=type("Cfg", (), {}))}
        with patch.dict(sys.modules, stubs):
            for v in VARIANTS:
                m = methods.get_method(v)
                spec = base.protocol.ALL_TASKS[TASKS[v]]
                m.register_task(spec)
                cfg = pickle.loads(pickle.dumps(captured[TASKS[v]]["kwargs"]["env_cfg_entry_point"]()))
                self.assertEqual(cfg.policy_variant, v)
                self.assertEqual(cfg.reward_version, 4)
                self.assertFalse({"action_scale", "reach_weight", "success_height", "scene"} & vars(type(cfg)).keys())
                self.assertEqual(runtime.agent_configuration("VTP", v)["agent"],
                                 runtime.agent_configuration("VTP")["agent"])
                self.assertTrue(methods.requires_occlusion_predictor(cfg))
                self.assertEqual(base.protocol.episode_steps(spec.reward_version), 150)
                self.assertEqual(len(base.protocol.evaluation_grid(spec.reward_version)), 1300)
                self.assertEqual(actor(v).mlp[0].in_features, 274)
        self.assertEqual(sum(dims("vtp_noalpha").values()), 10549)
        self.assertEqual(sum(dims("vtp_nogru").values()), 1333)
        self.assertFalse(methods.get_method("vtp_noalpha").SUPPORTS_ALPHA_RECORDING)
        self.assertTrue(methods.get_method("vtp_nogru").SUPPORTS_ALPHA_RECORDING)

    def test_original_shared_layers_keep_seeded_initialization(self):
        torch.manual_seed(43)
        original = base.models.make_actor(*base.spaces(), "cpu",
            runtime.agent_configuration("VTP")["models"]["policy"])
        reference = original.state_dict()
        for v in VARIANTS:
            torch.manual_seed(43)
            model = actor(v)
            for key, value in model.state_dict().items():
                if key in reference:
                    torch.testing.assert_close(value, reference[key], rtol=0, atol=0)
        self.assertFalse(hasattr(actor("vtp_noalpha"), "alpha_gate"))
        self.assertFalse(any(isinstance(m, torch.nn.GRU) for m in actor("vtp_nogru").modules()))

    def test_noalpha_is_exact_branch_sum_and_not_average(self):
        model = actor("vtp_noalpha").eval()
        original = base.models.make_actor(*base.spaces(), "cpu",
            runtime.agent_configuration("VTP")["models"]["policy"]).eval()
        incompatible = original.load_state_dict(model.state_dict(), strict=False)
        self.assertTrue(all(k.startswith("alpha_gate.") for k in incompatible.missing_keys))
        self.assertFalse(incompatible.unexpected_keys)
        obs = base.sample_obs(n=3)
        with patch.object(original.alpha_gate, "forward", return_value=torch.ones(3, 1)):
            pure, _ = capture_features(original, obs)
        with patch.object(original.alpha_gate, "forward", return_value=torch.zeros(3, 1)):
            cross, _ = capture_features(original, obs)
        actual, (mean, _, _) = capture_features(model, obs)
        expected = torch.cat((pure[:, :256] + cross[:, :256], obs["proprio_obs"]), -1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(mean.shape, (3, 5))
        changed = dict(obs, tactile_contact_ratio=torch.zeros(3, 4), aux_occlusion_gt=torch.ones(3, 1))
        for key in base.protocol.CRITIC_DIMS:
            changed[key] = torch.randn_like(obs[key]) * 1000
        torch.testing.assert_close(model.compute({"states": changed})[0], mean, rtol=0, atol=0)

    def test_nogru_current_frame_projection_keeps_alpha_and_auxiliary_loss(self):
        model = actor("vtp_nogru")
        self.assertIs(type(model).compute, base.models.PaperActor.compute)
        obs = {k: v.requires_grad_() for k, v in base.sample_obs(n=2, dims=dims("vtp_nogru")).items()}
        mean, _, extra = model.compute({"states": obs})
        self.assertTrue(torch.isfinite(mean).all())
        self.assertEqual(extra["alpha_values"].shape, (2, 1))
        self.assertTrue(((extra["alpha_values"] > 0) & (extra["alpha_values"] < 1)).all())
        (mean.square().sum() + extra["aux_loss"]).backward()
        for key in base.protocol.TACTILE_KEYS:
            self.assertEqual(model.tactile_current_proj[key][0].in_features, 256)
            self.assertEqual(model.tactile_current_proj[key][0].out_features, 64)
            self.assertGreater(float(obs[key].grad.abs().sum()), 0)
        for key in base.protocol.CRITIC_DIMS:
            self.assertIsNone(obs[key].grad)
        self.assertGreater(float(model.alpha_gate[0].weight.grad.abs().sum()), 0)
        self.assertGreater(float(model.occlusion_head[1].weight.grad.abs().sum()), 0)

    def test_actual_environment_uses_original_rgb_contacts_and_history_lengths(self):
        for v, window in (("vtp_noalpha", 10), ("vtp_nogru", 1)):
            with self.subTest(variant=v):
                env = object.__new__(base.environment_class_without_isaac())
                n = 2
                env.device, env.num_envs, env.common_step_counter = "cpu", n, 0
                env.cfg = types.SimpleNamespace(modality="VTP", reward_version=4, policy_variant=v,
                    vision_profile="Downsample32", observation_space=dims(v))
                env.history = methods.get_method(v).observation_state(n, "cpu")
                env.encoders = Mock(return_value=(torch.ones(n, 256), torch.ones(n, 4, 256)))
                ratios = torch.tensor([[.1, .2, .3, .4], [.4, .3, .2, .1]])
                env._touch = Mock(return_value=(torch.zeros(n, 4, 3, 2, 2), ratios))
                env.third_person_camera = types.SimpleNamespace(data=types.SimpleNamespace(output={"rgb": torch.zeros(n, 2, 2, 3)}))
                env._rgb = lambda raw, h, w: torch.zeros(n, 3, h, w)
                env._feature_step, env._features, env._previous_tcp = -1, None, None
                env._previous_tcp_valid = torch.zeros(n, dtype=torch.bool)
                env._tcp_world = lambda: torch.zeros(n, 3)
                env._body_idx = 0
                env._robot = types.SimpleNamespace(data=types.SimpleNamespace(joint_pos=torch.zeros(n, 9), joint_vel=torch.zeros(n, 9),
                    body_link_pos_w=torch.zeros(n, 1, 3), body_link_quat_w=torch.ones(n, 1, 4),
                    body_link_lin_vel_w=torch.zeros(n, 1, 3), body_link_ang_vel_w=torch.zeros(n, 1, 3)))
                env._can = types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=torch.ones(n, 3), root_quat_w=torch.ones(n, 4),
                    root_lin_vel_w=torch.zeros(n, 3), root_ang_vel_w=torch.zeros(n, 3)))
                env.scene = types.SimpleNamespace(env_origins=torch.zeros(n, 3))
                env.predictor = Mock(return_value=torch.full((n, 1), .3))
                first = env._get_observations()["policy"]
                duplicate = env._get_observations()["policy"]
                self.assertEqual(set(first), set(dims(v)))
                torch.testing.assert_close(first["tactile_contact_ratio"], ratios)
                self.assertEqual(env.history.values.shape, (n, 4, window, 256))
                env.encoders.assert_called_once()
                for key in first:
                    torch.testing.assert_close(first[key], duplicate[key], rtol=0, atol=0)
                env.common_step_counter = 1
                env.encoders.return_value = (torch.full((n, 256), 2.), torch.full((n, 4, 256), 2.))
                newer = env._get_observations()["policy"]
                self.assertTrue((env.history.values[:, :, -1] == 2).all())
                if window == 10:
                    self.assertTrue((env.history.values[:, :, :-1] == 1).all())
                self.assertEqual(actor(v).compute({"states": newer})[0].shape, (n, 5))
                env.history.reset([0])
                env.encoders.return_value = (torch.full((n, 256), 3.), torch.full((n, 4, 256), 3.))
                env._get_observations()
                self.assertTrue((env.history.values[0] == 3).all())
                self.assertTrue((env.history.values[1, :, -1] == 2).all())

    def test_both_methods_real_ppo_update_and_exact_save_restore(self):
        for v in VARIANTS:
            with self.subTest(variant=v):
                cfg = deepcopy(runtime.agent_configuration("VTP", v))
                cfg["agent"].update(rollouts=4, learning_epochs=1, mini_batches=2)
                cfg["agent"]["experiment"].update(write_interval=0, checkpoint_interval=0)
                wrapped = types.SimpleNamespace(observation_space=base.spaces(dims(v))[0],
                    action_space=base.spaces(dims(v))[1], device="cpu", num_envs=2)
                manifest = {"spec": base.protocol.ALL_TASKS[TASKS[v]].to_dict()}
                agent = runtime.build_agent(wrapped, cfg, training=True, manifest=manifest)
                agent.init(trainer_cfg={"timesteps": 4})
                agent.set_running_mode("train")
                before = agent.policy.mlp[0].weight.detach().clone()
                for step in range(4):
                    obs = flatten_tensorized_space(base.sample_obs(n=2, dims=dims(v)))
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
                        expected = agent.policy.compute({"states": agent._state_preprocessor(obs, train=False)})[0]
                        actual = restored.policy.compute({"states": restored._state_preprocessor(obs, train=False)})[0]
                    torch.testing.assert_close(expected, actual, rtol=0, atol=0)
                    wrong = "vtp_nogru" if v == "vtp_noalpha" else "vtp_noalpha"
                    with self.assertRaises(ValueError):
                        runtime.build_agent(wrapped, cfg, training=False,
                            manifest={"spec": base.protocol.ALL_TASKS[TASKS[wrong]].to_dict()})


if __name__ == "__main__":
    unittest.main(verbosity=2)
