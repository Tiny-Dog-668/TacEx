"""CPU-only contract checks for the historical plain-VT comparison method."""

from copy import deepcopy
from pathlib import Path
import pickle
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
from torch import nn
import yaml

REPO = next(p for p in Path(__file__).resolve().parents if (p/"scripts/paper_grasping/_bootstrap.py").is_file())
sys.path.insert(0, str(REPO/"source/tacex_tasks/test"))
import test_paper_grasping_offline as base

config = base.bootstrap.offline_module("methods.vt_legacy.config")
state = base.bootstrap.offline_module("methods.vt_legacy.observations")
methods = base.bootstrap.offline_module("methods")
runtime = base.bootstrap.offline_module("runtime")
TASK = "TacEx-Paper-VTLegacy-Downsample32-Drawer-Occlusion-Cuboid-v3"
DIMS = base.protocol.observation_dims("VTP", 4, "vt_legacy")


class OfflineConfig(types.SimpleNamespace):
    def to_dict(self):
        return vars(self)


class EncoderArtifactStub:
    def save(self, path):
        torch.save({"test_encoder": torch.tensor([1.])}, path)


class LegacyVTTests(unittest.TestCase):
    def actor(self):
        return base.models.make_actor(*base.spaces(DIMS), "cpu",
            runtime.agent_configuration("VTP", "vt_legacy")["models"]["policy"])

    def test_six_tasks_observations_factory_and_common_ppo(self):
        specs = [s for s in base.protocol.METHOD_TASKS.values() if s.policy_variant == "vt_legacy"]
        self.assertEqual((len(specs), len(base.protocol.ALL_TASKS), sum(DIMS.values())), (6, 159, 1328))
        for spec in specs:
            self.assertEqual(spec.actor_keys, ("third_resnet", *base.protocol.TACTILE_KEYS, "proprio_obs"))
            self.assertEqual(base.protocol.episode_steps(spec.reward_version), 150)
            self.assertEqual(base.protocol.training_bounds(spec.reward_version), (.515, .640, -.1192, .1326))
            self.assertEqual(sum(base.protocol.observation_dims("VTP", 4, spec.policy_variant).values()), 1328)
            self.assertEqual(len(base.protocol.evaluation_grid(spec.reward_version)), 1300)
        cfg = runtime.agent_configuration("VTP", "vt_legacy")
        self.assertEqual(cfg["agent"], runtime.agent_configuration("VTP", "vtp_concat")["agent"])
        self.assertEqual(cfg["models"]["value"], {"class": "PaperCritic"})
        self.assertEqual(cfg["trainer"]["timesteps"], 200000)
        self.assertFalse(methods.requires_occlusion_predictor(types.SimpleNamespace(modality="VTP", policy_variant="vt_legacy")))
        self.assertEqual(type(self.actor()).__name__, "VTLegacyActor")
        wrong = deepcopy(cfg["models"]["policy"]); wrong["class"] = "VTPConcatActor"
        with self.assertRaises(ValueError): base.models.make_actor(*base.spaces(DIMS), "cpu", wrong)

    def test_matches_historical_yaml_branch_widths_and_activations(self):
        old = yaml.safe_load((base.PACKAGE.parent/"occluded_grasping/agents/ppo_vt.yaml").read_text())
        branches = {b["name"]: b for b in old["models"]["policy"]["network"]}
        actor = self.actor()
        self.assertEqual(branches["tactile_resnet"]["layers"], [256])
        self.assertEqual((actor.tactile_projection[0].in_features, actor.tactile_projection[0].out_features), (1024, 256))
        self.assertIsInstance(actor.tactile_projection[1], nn.ELU)
        layers = [layer for layer in actor.mlp if isinstance(layer, nn.Linear)]
        self.assertEqual([layer.out_features for layer in layers], branches["net"]["layers"])
        self.assertEqual([layer.in_features for layer in layers], [530, 512, 256, 128])
        self.assertEqual((actor.mu.in_features, actor.mu.out_features), (64, 5))
        self.assertFalse(any(isinstance(layer, (nn.LayerNorm, nn.GRU, nn.MultiheadAttention)) for layer in actor.modules()))

    def test_fusion_order_actor_whitelist_and_gradients(self):
        actor = self.actor(); obs = {k: v.requires_grad_() for k, v in base.sample_obs(3, DIMS).items()}
        with (patch.object(actor.tactile_projection[0], "forward", wraps=actor.tactile_projection[0].forward) as touch,
              patch.object(actor.mlp[0], "forward", wraps=actor.mlp[0].forward) as fusion):
            mean, _, extra = actor.compute({"states": obs})
        torch.testing.assert_close(touch.call_args.args[0], torch.cat([obs[k] for k in base.protocol.TACTILE_KEYS], -1))
        expected = torch.cat((obs["third_resnet"], actor.tactile_projection(touch.call_args.args[0]), obs["proprio_obs"]), -1)
        torch.testing.assert_close(fusion.call_args.args[0], expected, rtol=0, atol=0)
        self.assertEqual((mean.shape, extra), (torch.Size([3, 5]), {}))
        altered = dict(obs)
        for k in base.protocol.CRITIC_DIMS: altered[k] = torch.randn_like(obs[k])*1e6
        altered.update(aux_occlusion_gt=torch.ones(3,1), tactile_contact_ratio=torch.ones(3,4),
                       tactile_gate=torch.ones(3,1), aux_contact_gt=torch.ones(3,1))
        torch.testing.assert_close(actor.compute({"states": altered})[0], mean, rtol=0, atol=0)
        mean.square().sum().backward()
        for k in base.protocol.ALL_TASKS[TASK].actor_keys:
            self.assertGreater(float(obs[k].grad.abs().sum()), 0.)
        for k in base.protocol.CRITIC_DIMS: self.assertIsNone(obs[k].grad)
        self.assertGreater(float(actor.tactile_projection[0].weight.grad.abs().sum()), 0.)

    def test_current_frame_cache_local_reset_and_snapshot(self):
        cache = state.CurrentFrameObservations(2, "cpu")
        v = torch.randn(2,256); t = torch.randn(2,4,256)
        first = cache.update(v, t, None, 0)
        repeated = cache.update(v+5, t+5, None, 0)
        for k in first: torch.testing.assert_close(first[k], repeated[k], rtol=0, atol=0)
        cache.reset(torch.tensor([0]))
        reset = cache.update(v+5, t+5, None, 0)
        for k in first:
            torch.testing.assert_close(reset[k][0], first[k][0]+5)
            torch.testing.assert_close(reset[k][1], first[k][1], rtol=0, atol=0)
        later = cache.update(v+9, t+9, None, 1)
        for k in first: torch.testing.assert_close(later[k], first[k]+9)
        torch.testing.assert_close(first["third_resnet"], v, rtol=0, atol=0)

    def test_registration_names_configs_and_pickle_roundtrip(self):
        captured = {}
        stubs = {"gymnasium": types.SimpleNamespace(register=lambda **kw: captured.update({kw["id"]: kw})),
                 "isaaclab.utils": types.SimpleNamespace(configclass=lambda cls: cls),
                 "paper_grasping_offline.scene": types.SimpleNamespace(PaperGraspCfg=type("Cfg", (), {}))}
        with patch.dict(sys.modules, stubs):
            for spec in base.protocol.METHOD_TASKS.values():
                if spec.policy_variant == "vt_legacy": config.register_task(spec)
            self.assertEqual(len(captured), 6)
            self.assertEqual(len({v["kwargs"]["env_cfg_entry_point"].__name__ for v in captured.values()}), 6)
            for task, entry in captured.items():
                cfg = pickle.loads(pickle.dumps(entry["kwargs"]["env_cfg_entry_point"]()))
                self.assertEqual((cfg.task_id, cfg.policy_variant, cfg.vt_legacy_history_frames), (task, "vt_legacy", 1))
                self.assertEqual(cfg.vt_legacy_input_order, config.INPUT_ORDER)
                self.assertTrue(entry["kwargs"]["skrl_cfg_entry_point"].endswith("vt_legacy.agents:ppo.yaml"))

    def test_real_cpu_ppo_update_and_exact_save_restore(self):
        from skrl.utils.spaces.torch import flatten_tensorized_space
        obs_space, action_space = base.spaces(DIMS)
        env = types.SimpleNamespace(observation_space=obs_space, action_space=action_space, device="cpu", num_envs=2)
        cfg = runtime.agent_configuration("VTP", "vt_legacy")
        cfg["agent"].update(rollouts=4, learning_epochs=1, mini_batches=2)
        cfg["agent"]["experiment"].update(write_interval=0, checkpoint_interval=0)
        manifest = {"spec": base.protocol.ALL_TASKS[TASK].to_dict()}
        agent = runtime.build_agent(env, cfg, training=True, manifest=manifest)
        agent.init(trainer_cfg={"timesteps": 4}); agent.set_running_mode("train")
        before = agent.policy.tactile_projection[0].weight.detach().clone()
        for step in range(4):
            obs = flatten_tensorized_space(base.sample_obs(2, DIMS))
            with torch.no_grad(): actions, _, _ = agent.act(obs, step, 4)
            agent.record_transition(obs, actions, torch.ones(2,1), obs, torch.zeros(2,1,dtype=torch.bool),
                torch.zeros(2,1,dtype=torch.bool), {}, step, 4)
            agent.post_interaction(step, 4)
        self.assertFalse(torch.equal(before, agent.policy.tactile_projection[0].weight))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"agent.pt"; agent.save(str(path))
            restored = runtime.build_agent(env, cfg, training=False, manifest=manifest)
            restored.init(trainer_cfg={"timesteps": 4}); restored.load(str(path))
            with torch.no_grad():
                expected = agent.policy.compute({"states": agent._state_preprocessor(obs, train=False)})[0]
                actual = restored.policy.compute({"states": restored._state_preprocessor(obs, train=False)})[0]
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)

    def test_artifacts_need_no_predictor_and_reject_other_method_checkpoints(self):
        cfg = OfflineConfig(task_id=TASK, modality="VTP", policy_variant="vt_legacy", reward_version=4,
            object_name="Cuboid", seed=42, scene=types.SimpleNamespace(num_envs=2), occlusion_predictor="",
            encoder_artifact="", robot_joint_pos_noise=.03, robot_joint_vel_noise=.1, action_noise_scale=.01,
            vt_legacy_history_frames=1)
        env = types.SimpleNamespace(cfg=cfg, encoders=EncoderArtifactStub(), scene_hash="scene", scene_identity={}, perception_execution={})
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp); manifest = runtime.save_run(env, runtime.agent_configuration("VTP", "vt_legacy"), run, ["test"], 200000)
            self.assertNotIn("params/occlusion_predictor.pt", manifest["files"])
            (run/"checkpoints").mkdir(); checkpoint = run/"checkpoints/agent_200000.pt"
            digest = torch.tensor(list(bytes.fromhex(base.artifacts.json_hash(manifest))), dtype=torch.uint8)
            torch.save({"paper_manifest": {"digest": digest}}, checkpoint)
            restored, _, _ = runtime.restored_cfg(TASK, checkpoint, evaluation=True, num_envs=2)
            self.assertEqual(restored.occlusion_predictor, "")
            for wrong in ["TacEx-Paper-VTPConcat-Downsample32-Drawer-Occlusion-Cuboid-v3",
                          "TacEx-Paper-VTP-Downsample32-Drawer-Occlusion-Cuboid-v3"]:
                with self.assertRaises(ValueError): base.artifacts.load_run(checkpoint, wrong)

    def test_precise_sources_and_existing_checkpoint_migrations(self):
        files = base.artifacts.code_identity()["files"]
        prefix = "source/tacex_tasks/tacex_tasks/paper_grasping/methods/vt_legacy/"
        self.assertIn(prefix+"actor.py", files); self.assertIn(prefix+"agents/ppo.yaml", files)
        self.assertFalse(any("/tests/" in p or "__pycache__" in p for p in files))
        compatibility = base.bootstrap.offline_module("compatibility")
        for old in [compatibility.BEFORE_VT_LEGACY, compatibility.BEFORE_ALPHA_RECORDING, compatibility.BEFORE_VTP_CONCAT]:
            self.assertTrue(compatibility.equivalent_p_optimization(old, files))
        wrong = dict(files); wrong[prefix+"agents/ppo.yaml"] = "unknown"
        self.assertFalse(compatibility.equivalent_p_optimization(compatibility.BEFORE_VT_LEGACY, wrong))


if __name__ == "__main__":
    unittest.main(verbosity=2)
