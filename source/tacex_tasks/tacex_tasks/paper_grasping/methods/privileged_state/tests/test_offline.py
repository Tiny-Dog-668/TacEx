"""Small CPU checks for the privileged reference; no Isaac/GPU startup."""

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

config = base.bootstrap.offline_module("methods.privileged_state.config")
runtime = base.bootstrap.offline_module("runtime")
TASK = "TacEx-Paper-PrivilegedState-Drawer-Occlusion-Cuboid-v3"
DIMS = base.protocol.observation_dims("P", 4, "privileged_state")


class PrivilegedTests(unittest.TestCase):
    def actor(self):
        return base.models.make_actor(*base.spaces(DIMS), "cpu",
            runtime.agent_configuration("P", "privileged_state")["models"]["policy"])

    def environment(self):
        env = object.__new__(base.environment_class_without_isaac())
        n = 2
        env.device, env.num_envs, env.common_step_counter = "cpu", n, 0
        env.cfg = types.SimpleNamespace(modality="P", reward_version=4,
            policy_variant="privileged_state", observation_space=DIMS)
        env.encoders = Mock(side_effect=AssertionError("PrivilegedState ran image encoders"))
        env._rgb = Mock(side_effect=AssertionError("PrivilegedState read RGB"))
        env._touch = Mock(side_effect=AssertionError("PrivilegedState read tactile images"))
        env.third_person_camera = env.history = env.predictor = None
        env._feature_step, env._features, env._previous_tcp = -1, None, None
        env._previous_tcp_valid = torch.zeros(n, dtype=torch.bool)
        env.scene = types.SimpleNamespace(env_origins=torch.tensor([[0., 0., 0.], [4., -2., 0.]]))
        origins = env.scene.env_origins
        env._tcp_world = lambda: origins + torch.tensor([.625, .125, .125])
        env._body_idx = 0
        quat = torch.tensor([[1., 0., 0., 0.]]).repeat(n, 1)
        env._robot = types.SimpleNamespace(data=types.SimpleNamespace(
            joint_pos=torch.zeros(n, 9), joint_vel=torch.zeros(n, 9),
            body_link_pos_w=(origins + torch.tensor([.625, .125, .25]))[:, None],
            body_link_quat_w=quat[:, None], body_link_lin_vel_w=torch.zeros(n, 1, 3),
            body_link_ang_vel_w=torch.zeros(n, 1, 3)))
        env._can = types.SimpleNamespace(data=types.SimpleNamespace(
            root_pos_w=origins + torch.tensor([.625, .125, .0625]), root_quat_w=quat,
            root_lin_vel_w=torch.zeros(n, 3), root_ang_vel_w=torch.zeros(n, 3)))
        return env

    def test_contract_registration_and_shared_ppo(self):
        spec = base.protocol.ALL_TASKS[TASK]
        self.assertEqual((spec.modality, spec.reward_version, sum(DIMS.values())), ("P", 4, 48))
        self.assertEqual(sum(DIMS[k] for k in spec.actor_keys), 41)
        self.assertEqual(base.protocol.sensor_execution("P", 4), {"vision": False, "touch": False})
        self.assertEqual(base.protocol.episode_steps(4), 150)
        self.assertEqual(len(base.protocol.evaluation_grid(4)), 1300)
        self.assertEqual(runtime.agent_configuration("P", "privileged_state")["agent"],
                         runtime.agent_configuration("P")["agent"])
        self.assertEqual(self.actor().mlp[0].in_features, 41)
        captured = {}
        stubs = {"gymnasium": types.SimpleNamespace(register=lambda **kw: captured.update({kw["id"]: kw})),
                 "isaaclab.utils": types.SimpleNamespace(configclass=lambda cls: cls),
                 "paper_grasping_offline.scene": types.SimpleNamespace(PaperGraspCfg=type("Cfg", (), {}))}
        with patch.dict(sys.modules, stubs):
            config.register_task(spec)
            cfg = pickle.loads(pickle.dumps(captured[TASK]["kwargs"]["env_cfg_entry_point"]()))
            self.assertEqual(cfg.privileged_state_input_keys, config.INPUT_KEYS)
            self.assertEqual(cfg.privileged_state_actor_input_dim, 41)
            self.assertFalse({"action_scale", "reach_weight", "success_height"} & vars(type(cfg)).keys())

    def test_actual_observations_no_images_and_invariant_to_lane_translation(self):
        env = self.environment()
        obs = env._get_observations()["policy"]
        self.assertEqual(set(obs), set(DIMS))
        torch.testing.assert_close(obs["critic_target_pos"], torch.tensor([[0., 0., -.0625]]).repeat(2, 1))
        actor = self.actor()
        mean = actor.compute({"states": obs})[0]
        self.assertEqual(mean.shape, (2, 5))
        torch.testing.assert_close(mean[0], mean[1], rtol=0, atol=0)
        env.common_step_counter = 1
        env._can.data.root_pos_w[:, 0] += .03125
        newer = env._get_observations()["policy"]
        self.assertTrue((newer["critic_target_pos"][:, 0] == .03125).all())
        self.assertFalse(torch.allclose(actor.compute({"states": newer})[0], mean))
        for f in (env.encoders, env._rgb, env._touch):
            f.assert_not_called()
        env.sim = types.SimpleNamespace(has_rtx_sensors=lambda: False, render=Mock())
        env.unwrapped = env
        runtime.warmup(env)
        env.sim.render.assert_not_called()

    def test_privileged_whitelist_and_original_p_stays_proprio_only(self):
        actor = self.actor()
        obs = {k: v.requires_grad_() for k, v in base.sample_obs(n=2, dims=DIMS).items()}
        mean = actor.compute({"states": obs})[0]
        mean.square().sum().backward()
        for key in config.INPUT_KEYS:
            self.assertIsNotNone(obs[key].grad)
            self.assertGreater(float(obs[key].grad.abs().sum()), 0)
        changed = dict(obs)
        for key in set(DIMS) - set(config.INPUT_KEYS):
            self.assertIsNone(obs[key].grad)
            changed[key] = obs[key] + 1000
        torch.testing.assert_close(actor.compute({"states": changed})[0], mean, rtol=0, atol=0)
        plain = base.models.make_actor(*base.spaces(DIMS), "cpu",
            runtime.agent_configuration("P")["models"]["policy"])
        first = plain.compute({"states": obs})[0]
        for key in base.protocol.CRITIC_DIMS:
            changed[key] = obs[key] + 100
        torch.testing.assert_close(plain.compute({"states": changed})[0], first, rtol=0, atol=0)
        self.assertFalse(torch.allclose(actor.compute({"states": changed})[0], mean))

    def test_real_ppo_update_and_exact_checkpoint_restore(self):
        cfg = deepcopy(runtime.agent_configuration("P", "privileged_state"))
        cfg["agent"].update(rollouts=4, learning_epochs=1, mini_batches=1)
        wrapped = types.SimpleNamespace(observation_space=base.spaces(DIMS)[0],
            action_space=base.spaces(DIMS)[1], device="cpu", num_envs=2)
        manifest = {"spec": base.protocol.ALL_TASKS[TASK].to_dict()}
        agent = runtime.build_agent(wrapped, cfg, training=True, manifest=manifest)
        agent.init(trainer_cfg={"timesteps": 4})
        before = agent.policy.mlp[0].weight.detach().clone()
        for step in range(4):
            obs = flatten_tensorized_space(base.sample_obs(n=2, dims=DIMS))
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
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                runtime.build_agent(wrapped, cfg, training=False,
                    manifest={"spec": base.protocol.ALL_TASKS["TacEx-Paper-P-Drawer-Occlusion-Cuboid-v3"].to_dict()})


if __name__ == "__main__":
    unittest.main(verbosity=2)
