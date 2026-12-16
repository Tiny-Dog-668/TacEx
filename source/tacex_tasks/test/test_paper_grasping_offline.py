"""Paper protocol tests without importing Isaac Sim or touching a GPU.

Run directly with the Isaac Lab environment's Python; unittest needs no pytest.
"""

import ast
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import gymnasium as gym
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
PACKAGE = REPO / "source/tacex_tasks/tacex_tasks/paper_grasping"
spec = importlib.util.spec_from_file_location("paper_bootstrap", REPO / "scripts/paper_grasping/_bootstrap.py")
bootstrap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bootstrap)
protocol = bootstrap.offline_module("protocol")
state = bootstrap.offline_module("state")
models = bootstrap.offline_module("models")
artifacts = bootstrap.offline_module("artifacts")
evaluation = bootstrap.offline_module("evaluation")
occlusion = bootstrap.offline_module("occlusion")
torch.set_num_threads(2)


def spaces(dims=None):
    dims = protocol.OBS_DIMS if dims is None else dims
    return gym.spaces.Dict({key: gym.spaces.Box(-np.inf, np.inf, (size,), np.float32)
                            for key, size in dims.items()}), gym.spaces.Box(-1, 1, (5,), np.float32)


def sample_obs(n=2, dims=None):
    return {key: torch.rand(n, size) for key, size in (protocol.OBS_DIMS if dims is None else dims).items()}


def environment_class_without_isaac():
    """Execute the real environment methods against narrow simulator interface stubs."""
    namespace = "paper_grasping_offline"
    stubs = {
        "isaaclab.assets": types.SimpleNamespace(Articulation=object, RigidObject=object),
        "isaaclab.controllers": types.SimpleNamespace(DifferentialIKController=object),
        "isaaclab.envs": types.SimpleNamespace(DirectRLEnv=object),
        "isaaclab.sensors": types.SimpleNamespace(TiledCamera=object),
        "isaaclab.sim": types.ModuleType("isaaclab.sim"),
        "isaaclab.utils.math": types.SimpleNamespace(sample_uniform=None),
        "isaaclab.utils": types.ModuleType("isaaclab.utils"),
        "isaaclab": types.ModuleType("isaaclab"),
        "tacex": types.SimpleNamespace(GelSightSensor=object),
        namespace + ".scene": types.SimpleNamespace(PaperGraspCfg=object),
        namespace + ".control": types.SimpleNamespace(PaperControl=type("Control", (), {})),
    }
    module = types.ModuleType(namespace + ".env_test")
    module.__package__ = namespace
    with patch.dict(sys.modules, stubs):
        exec(compile((PACKAGE / "env.py").read_text(), str(PACKAGE / "env.py"), "exec"), module.__dict__)
    return module.PaperGraspEnv


class ProtocolTests(unittest.TestCase):
    def test_task_matrix_and_actual_registration(self):
        self.assertEqual(len(protocol.TASKS), 18)
        self.assertEqual(len(protocol.LEGACY_TASKS), 18)
        self.assertEqual(len(protocol.NONTERMINAL_TASKS), 18)
        self.assertEqual(len(protocol.ALL_TASKS), 186)
        self.assertEqual(len(protocol.METHOD_TASKS), 114)
        self.assertEqual(len(protocol.TERMINAL_TASKS), 18)
        self.assertTrue(all(k.endswith("-v3") for k in protocol.TASKS))
        self.assertTrue(all(k.endswith("-v2") for k in protocol.TERMINAL_TASKS))
        self.assertTrue(all(k.endswith("-v1") for k in protocol.NONTERMINAL_TASKS))
        self.assertTrue(all(k.endswith("-v0") for k in protocol.LEGACY_TASKS))
        captured = {}
        def register(**kwargs):
            self.assertNotIn(kwargs["id"], captured)
            captured[kwargs["id"]] = kwargs
        stubs = {"gymnasium": types.SimpleNamespace(register=register),
                 "isaaclab.utils": types.SimpleNamespace(configclass=lambda cls: cls),
                 "paper_grasping_offline.scene": types.SimpleNamespace(PaperGraspCfg=type("Cfg", (), {}))}
        env = {"__name__": "paper_registration", "__package__": "paper_grasping_offline"}
        with patch.dict(sys.modules, stubs):
            exec(compile((PACKAGE / "__init__.py").read_text(), "registration", "exec"), env)
        self.assertEqual(captured.keys(), protocol.ALL_TASKS.keys())
        for task, task_spec in protocol.ALL_TASKS.items():
            cfg = captured[task]["kwargs"]["env_cfg_entry_point"]
            self.assertEqual((cfg.object_name, cfg.modality, cfg.vision_profile),
                             (task_spec.object_name, task_spec.modality, task_spec.vision))
            self.assertEqual(getattr(cfg, "policy_variant", "default"), task_spec.policy_variant)
            self.assertNotIn("aux_occlusion_gt", task_spec.actor_keys)
            if task_spec.policy_variant == "privileged_state":
                oracle = bootstrap.offline_module("methods.privileged_state.config")
                self.assertEqual(task_spec.actor_keys, oracle.INPUT_KEYS)
                self.assertEqual(task_spec.modality, "P")
            else:
                self.assertFalse(set(task_spec.actor_keys) & protocol.CRITIC_DIMS.keys())

    def test_independent_code_and_shared_physics(self):
        for file in PACKAGE.glob("*.py"):
            tree = ast.parse(file.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn("occluded_grasping", node.module or "", file.name)
                if isinstance(node, ast.Import):
                    self.assertTrue(all("occluded_grasping" not in item.name for item in node.names))
        tree = ast.parse((PACKAGE / "scene.py").read_text())
        cfg = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PaperGraspCfg")
        post = next(n for n in cfg.body if isinstance(n, ast.FunctionDef))
        # Modality may change only the observation schema, not physical spawning.
        for statement in post.body:
            if any(isinstance(n, ast.Attribute) and n.attr == "modality" for n in ast.walk(statement)):
                self.assertIsInstance(statement, ast.Assign)
                self.assertEqual(statement.targets[0].attr, "observation_space")
        import yaml
        configs = [yaml.safe_load((PACKAGE / f"agents/ppo_{m.lower()}.yaml").read_text())
                   for m in ("P", "VP", "TP", "VTP")]
        agents = []
        for cfg in configs:
            shared = deepcopy(cfg["agent"])
            shared.pop("aux_enable")
            agents.append(shared)
        self.assertTrue(all(a == agents[0] for a in agents))
        self.assertTrue(all(c["models"]["value"] == configs[0]["models"]["value"] for c in configs))

    def test_grid_and_early_done_lanes(self):
        grid = protocol.grid800()
        self.assertEqual(len(grid), 800)
        self.assertEqual(len({(x, y) for _, x, y in grid}), 800)
        self.assertEqual(grid[0], (0, .54, -.12))
        self.assertEqual(grid[-1], (799, .615, .125))
        trials = protocol.schedule800(2)
        lanes = protocol.TrialLanes(trials, 37)
        first = lanes.next(0)
        second = lanes.next(0)  # env 0 terminates again before env 1.
        self.assertEqual((first["trial_index"], second["trial_index"], lanes.next(1)["trial_index"]), (0, 37, 1))
        observed = {0, 37, 1}
        for env_id in range(37):
            while True:
                item = lanes.next(env_id)
                if item is None:
                    break
                self.assertNotIn(item["trial_index"], observed)
                observed.add(item["trial_index"])
        self.assertEqual(observed, set(range(1600)))

    def test_complete_counts_and_aggregation(self):
        schedule = protocol.schedule800(2)
        rows = [{**row, "success": int(row["grid_index"] % 2 == 0),
                 "initial_occlusion": (row["grid_index"] % 10) / 10} for row in schedule]
        with tempfile.TemporaryDirectory() as tmp:
            evaluation.aggregate(list(reversed(rows)), schedule, Path(tmp), {})
            summary = json.loads((Path(tmp) / "summary.json").read_text())
            self.assertEqual(summary["trials"], 1600)
            self.assertEqual(summary["successes"], 800)
            self.assertEqual(summary["success_rate"], .5)
            self.assertLess(summary["wilson95_low"], .5)
            self.assertGreater(summary["wilson95_high"], .5)
        with self.assertRaises(ValueError):
            evaluation.validate_trials(rows[:-1], schedule)
        with self.assertRaises(ValueError):
            evaluation.validate_trials(rows + [rows[0]], schedule)


class GUICompatibilityTests(unittest.TestCase):
    def test_gui_query_flag_preserves_scene_hash_but_physics_changes_do_not(self):
        cls = environment_class_without_isaac()
        namespace = cls._get_rewards.__globals__
        contract = namespace["scene_contract"]
        with tempfile.TemporaryDirectory() as tmp:
            asset = Path(tmp) / "robot.usd"
            asset.write_text("robot geometry")
            data = {key: {} for key in ("sim", "ground", "light", "robot", "can", "third_person_camera",
                *namespace["PANELS"], *(f"gsmini_{name}" for name in protocol.SENSORS))}
            data["sim"] = {"device": "cpu", "dt": 1/60, "enable_scene_query_support": False,
                           "physx": {"solver_type": 1}}
            data["can"] = {"mass": .1}
            cfg = types.SimpleNamespace(to_dict=lambda: deepcopy(data), decimation=1,
                scene=types.SimpleNamespace(env_spacing=2., replicate_physics=True),
                robot=types.SimpleNamespace(spawn=types.SimpleNamespace(usd_path=str(asset))))
            headless = contract(cfg)
            self.assertFalse(headless["sim"]["enable_scene_query_support"])
            data["sim"]["enable_scene_query_support"] = True
            gui = contract(cfg)
            self.assertEqual(artifacts.json_hash(gui), artifacts.json_hash(headless))
            self.assertTrue(data["sim"]["enable_scene_query_support"])
            data["sim"]["dt"] = 1/30
            self.assertNotEqual(artifacts.json_hash(contract(cfg)), artifacts.json_hash(headless))
            data["sim"]["dt"] = 1/60
            data["can"]["mass"] = .2
            self.assertNotEqual(artifacts.json_hash(contract(cfg)), artifacts.json_hash(headless))
            data["can"]["mass"] = .1
            asset.write_text("different robot geometry")
            self.assertNotEqual(artifacts.json_hash(contract(cfg)), artifacts.json_hash(headless))

    def test_evaluation_prints_original_exception_before_app_shutdown(self):
        tree = ast.parse((REPO / "scripts/paper_grasping/evaluate_800.py").read_text())
        entry = tree.body[-1]
        self.assertIsInstance(entry, ast.Try)
        events = []
        def fail():
            raise ValueError("original scene mismatch")
        namespace = {"main": fail, "BaseException": BaseException,
                     "traceback": types.SimpleNamespace(print_exc=lambda: events.append("traceback")),
                     "app": types.SimpleNamespace(close=lambda: events.append("close"))}
        with self.assertRaisesRegex(ValueError, "original scene mismatch"):
            exec(compile(ast.Module(body=[entry], type_ignores=[]), "evaluation_entry", "exec"), namespace)
        self.assertEqual(events, ["traceback", "close"])
        compatibility = bootstrap.offline_module("compatibility")
        with self.assertWarns(UserWarning):
            artifacts.verify_code({"files": compatibility.BEFORE_GUI_CONTRACT})


class PerceptionExecutionTests(unittest.TestCase):
    def test_p_does_not_create_third_camera_but_keeps_four_touch_cameras(self):
        cls = environment_class_without_isaac()
        for modality, capture in (("P", False), ("P", True), ("VP", False), ("TP", False), ("VTP", False)):
            env = object.__new__(cls)
            env.cfg = types.SimpleNamespace(modality=modality, capture_third_person=capture,
                robot=object(), can=object(), third_person_camera=object(),
                ground=types.SimpleNamespace(prim_path="ground", spawn=types.SimpleNamespace(func=Mock()),
                                             init_state=types.SimpleNamespace(pos=(0, 0, 0), rot=(1, 0, 0, 0))),
                light=types.SimpleNamespace(prim_path="light", spawn=types.SimpleNamespace(func=Mock())),
                **{f"gsmini_{name}": object() for name in protocol.SENSORS})
            env.scene = types.SimpleNamespace(articulations={}, rigid_objects={}, sensors={},
                                              clone_environments=Mock())
            env._spawn_drawer_scene_geometry = Mock()
            camera, touch = Mock(return_value=object()), Mock(return_value=object())
            with patch.dict(cls._setup_scene.__globals__, {"Articulation": Mock(), "RigidObject": Mock(),
                            "TiledCamera": camera, "GelSightSensor": touch}):
                env._setup_scene()
            self.assertEqual(camera.call_count, int(modality != "P" or capture))
            self.assertEqual(touch.call_count, 4)
            self.assertEqual("third_person_camera" in env.scene.sensors, modality != "P" or capture)

    def test_p_observations_skip_all_encoders_and_keep_schema(self):
        cls = environment_class_without_isaac()
        env = object.__new__(cls)
        n = 2
        env.device, env.num_envs, env.common_step_counter = "cpu", n, 0
        env.cfg = types.SimpleNamespace(modality="P", vision_profile="Full")
        env.third_person_camera = None
        env.encoders = Mock(side_effect=AssertionError("P ran encoders"))
        env._rgb = Mock(side_effect=AssertionError("P read third-person pixels"))
        env._touch = Mock(return_value=(None, torch.rand(n, 4)))
        env.history = state.TactileHistory(n, "cpu")
        env._feature_step, env._features = -1, None
        env._previous_tcp = None
        env._previous_tcp_valid = torch.zeros(n, dtype=torch.bool)
        env._tcp_world = lambda: torch.zeros(n, 3)
        env._body_idx = 0
        robot = types.SimpleNamespace(joint_pos=torch.rand(n, 9), joint_vel=torch.rand(n, 9),
            body_link_pos_w=torch.rand(n, 9, 3), body_link_quat_w=torch.rand(n, 9, 4),
            body_link_lin_vel_w=torch.rand(n, 9, 3), body_link_ang_vel_w=torch.rand(n, 9, 3))
        env._robot = types.SimpleNamespace(data=robot)
        env._can = types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=torch.rand(n, 3),
            root_quat_w=torch.rand(n, 4), root_lin_vel_w=torch.rand(n, 3), root_ang_vel_w=torch.rand(n, 3)))
        env.scene = types.SimpleNamespace(env_origins=torch.zeros(n, 3))
        env.predictor = None
        for step in (0, 1):
            env.common_step_counter = step
            obs = env._get_observations()["policy"]
            self.assertEqual(set(obs), set(protocol.OBS_DIMS))
            for key, size in protocol.OBS_DIMS.items():
                self.assertEqual(obs[key].shape, (n, size), key)
            for key in ("third_resnet", *protocol.TACTILE_KEYS):
                self.assertEqual(obs[key].count_nonzero(), 0, key)
            torch.testing.assert_close(obs["proprio_obs"], torch.cat((robot.joint_pos, robot.joint_vel), -1))
        env.encoders.assert_not_called()
        env._rgb.assert_not_called()
        self.assertEqual(env._touch.call_count, 2)
        self.assertFalse(env.history.pending.any())

    def test_zero_unused_slots_preserve_p_actor_critic_and_scaler(self):
        from skrl.utils.spaces.torch import flatten_tensorized_space
        obs_space, action_space = spaces()
        old = sample_obs(4)
        optimized = {key: torch.zeros_like(value) if key in ("third_resnet", *protocol.TACTILE_KEYS) else value
                     for key, value in old.items()}
        old_scaler = models.PaperStateScaler(obs_space, device="cpu")
        new_scaler = models.PaperStateScaler(obs_space, device="cpu")
        old_states = old_scaler(flatten_tensorized_space(old), train=True)
        new_states = new_scaler(flatten_tensorized_space(optimized), train=True)
        actor = models.PaperActor(obs_space, action_space, "cpu", modality="P")
        critic = models.PaperCritic(obs_space, action_space, "cpu")
        torch.testing.assert_close(actor.compute({"states": old_states})[0],
                                   actor.compute({"states": new_states})[0], rtol=0, atol=0)
        torch.testing.assert_close(critic.compute({"states": old_states})[0],
                                   critic.compute({"states": new_states})[0], rtol=0, atol=0)

    def test_p_encoder_placeholder_has_no_network_weights(self):
        encoders = bootstrap.offline_module("encoders")
        rng = torch.random.get_rng_state().clone()
        unused = encoders.UnusedEncoders()
        torch.testing.assert_close(rng, torch.random.get_rng_state())
        self.assertEqual(list(unused.parameters()), [])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "encoders.pt"
            unused.save(path)
            self.assertTrue(torch.load(path, weights_only=True)["unused"])
            with self.assertRaises(ValueError):
                encoders.FrozenEncoders(artifact=path)
        with self.assertRaises(RuntimeError):
            unused()

    def test_only_exact_registered_source_migration_is_accepted(self):
        compatibility = bootstrap.offline_module("compatibility")
        current = artifacts.code_identity()
        old = {"files": compatibility.BEFORE_P_OPTIMIZATION}
        with self.assertWarns(UserWarning):
            artifacts.verify_code(old)
        unknown = deepcopy(old)
        unknown["files"]["source/tacex_tasks/tacex_tasks/paper_grasping/env.py"] = "unregistered"
        with self.assertRaises(ValueError):
            artifacts.verify_code(unknown)
        changed = deepcopy(current)
        changed["files"]["source/tacex_tasks/tacex_tasks/paper_grasping/control.py"] = "reward_or_dynamics_drift"
        with patch.object(artifacts, "code_identity", return_value=changed), self.assertRaises(ValueError):
            artifacts.verify_code(old)


class RewardConsoleTests(unittest.TestCase):
    def test_window_means_cadence_resume_and_tail(self):
        console_type = bootstrap.offline_module("ppo").RewardConsole
        lines = []
        console = console_type(200, writer=lines.append)
        for step in range(199):
            console.record(torch.tensor([[1.], [3.]]), {"log": {"reward/reach": torch.tensor(2.)}}, step, 401)
        self.assertEqual(lines, [])
        rewards = torch.tensor([[1.], [3.]])
        console.record(rewards, {"log": {"reward/reach": torch.tensor(2.), "success_rate_cumulative": .99},
                                 "paper_episode_counts": {"completed": 4, "successes": 1}}, 199, 401)
        self.assertIn("step=200/401 window_steps=200 reward_mean=2.0000 reach=2.0000 success_rate=25.00%", lines[0])
        torch.testing.assert_close(rewards, torch.tensor([[1.], [3.]]))
        console.record(torch.tensor([[9.]]), {}, 400, 401)
        self.assertIn("window_steps=1 reward_mean=9.0000", lines[-1])
        self.assertIn("success_rate=N/A successful_episodes=0 completed_episodes=0", lines[-1])
        resumed = console_type(200, writer=lines.append)
        for step in range(350, 400):
            resumed.record(torch.ones(2, 1), {}, step, 1000)
        self.assertIn("step=400/1000 window_steps=50 reward_mean=1.0000", lines[-1])
        disabled = console_type(0, writer=Mock(side_effect=AssertionError("disabled print")))
        disabled.record(None, None, 199, 200)

    def test_success_counts_are_weighted_by_episodes_and_reset_each_window(self):
        console_type = bootstrap.offline_module("ppo").RewardConsole
        lines = []
        console = console_type(2, writer=lines.append)
        console.record(torch.ones(2, 1), {"paper_episode_counts": {"completed": 1, "successes": 1}}, 0, 6)
        console.record(torch.ones(2, 1), {"paper_episode_counts": {"completed": 3, "successes": 0}}, 1, 6)
        self.assertIn("success_rate=25.00% successful_episodes=1 completed_episodes=4", lines[-1])
        for step in (2, 3):
            console.record(torch.ones(2, 1), {"paper_episode_counts": {"completed": 0, "successes": 0}}, step, 6)
        self.assertIn("success_rate=N/A successful_episodes=0 completed_episodes=0", lines[-1])
        for step in (4, 5):
            console.record(torch.ones(2, 1), {"paper_episode_counts": {"completed": 2, "successes": 2}}, step, 6)
        self.assertIn("success_rate=100.00% successful_episodes=4 completed_episodes=4", lines[-1])

    def test_console_runs_before_ppo_mutates_rewards_and_accepts_exact_source_transition(self):
        ppo = bootstrap.offline_module("ppo")
        agent = object.__new__(ppo.PaperPPO)
        lines = []
        agent.reward_console = ppo.RewardConsole(1, writer=lines.append)
        rewards = torch.ones(2, 1)
        with patch.object(ppo.PPO, "record_transition", side_effect=lambda *args: args[2].add_(100)) as parent:
            agent.record_transition(None, None, rewards, None, None, None, {}, 0, 1)
        parent.assert_called_once()
        self.assertIn("reward_mean=1.0000", lines[0])
        compatibility = bootstrap.offline_module("compatibility")
        with self.assertWarns(UserWarning):
            artifacts.verify_code({"files": compatibility.BEFORE_REWARD_CONSOLE})
        with self.assertWarns(UserWarning):
            artifacts.verify_code({"files": compatibility.BEFORE_WINDOW_SUCCESS})
        changed = deepcopy(compatibility.BEFORE_REWARD_CONSOLE)
        changed["source/tacex_tasks/tacex_tasks/paper_grasping/scene.py"] = "changed_physics"
        with self.assertRaises(ValueError):
            artifacts.verify_code({"files": changed})


class NoContactProtocolTests(unittest.TestCase):
    def test_sensor_matrix_and_headless_launcher(self):
        import os
        for modality, vision, touch in (("P", False, False), ("VP", True, False),
                                        ("TP", False, True), ("VTP", True, True)):
            self.assertEqual(protocol.sensor_execution(modality), {"vision": vision, "touch": touch})
            args = types.SimpleNamespace(task=protocol.TaskSpec("Cuboid", modality).task_id,
                                         gui=False, headless=False, enable_cameras=True)
            with patch.dict(os.environ):
                bootstrap.configure_launcher(args)
                self.assertTrue(args.headless)
                self.assertEqual(args.enable_cameras, vision or touch)
                self.assertEqual(os.environ["ENABLE_CAMERAS"], str(int(vision or touch)))
        self.assertEqual(sum(protocol.observation_dims("P").values()), 48)
        self.assertEqual(sum(protocol.observation_dims("VP").values()), 304)

    def test_actual_sensor_construction_excludes_unused_cameras(self):
        cls = environment_class_without_isaac()
        for modality in ("P", "VP", "TP", "VTP"):
            env = object.__new__(cls)
            env.cfg = types.SimpleNamespace(modality=modality, reward_version=2, capture_third_person=False,
                robot=object(), can=object(), third_person_camera=object(),
                ground=types.SimpleNamespace(prim_path="ground", spawn=types.SimpleNamespace(func=Mock()),
                                             init_state=types.SimpleNamespace(pos=(0, 0, 0), rot=(1, 0, 0, 0))),
                light=types.SimpleNamespace(prim_path="light", spawn=types.SimpleNamespace(func=Mock())),
                **{f"gsmini_{name}": object() for name in protocol.SENSORS})
            env.scene = types.SimpleNamespace(articulations={}, rigid_objects={}, sensors={},
                                              clone_environments=Mock())
            env._spawn_drawer_scene_geometry = Mock()
            camera, touch = Mock(return_value=object()), Mock(return_value=object())
            with patch.dict(cls._setup_scene.__globals__, {"Articulation": Mock(), "RigidObject": Mock(),
                            "TiledCamera": camera, "GelSightSensor": touch}):
                env._setup_scene()
            self.assertEqual(camera.call_count, int("V" in modality))
            self.assertEqual(touch.call_count, 4 * int("T" in modality))
            self.assertFalse(env.perception_execution["tactile_reward_images"])

    def test_all_four_rewards_are_image_independent(self):
        cls = environment_class_without_isaac()
        rewards_by_modality = []
        for modality in ("P", "VP", "TP", "VTP"):
            env = object.__new__(cls)
            env.device, env.num_envs = "cpu", 2
            env.cfg = types.SimpleNamespace(modality=modality, reward_version=2, success_height=.1,
                success_hold_steps=5, reach_sigma=.15, lift_reward_start_height=.05,
                reach_weight=5., lift_weight=15., success_reward_weight=100.,
                drop_after_success_penalty_weight=150., tactile_inner_contact_reward_weight=1e9,
                tactile_down_contact_reward_weight=1e9)
            positions = torch.tensor([[0., 0., .2], [0., 0., .05]])
            env._can = types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=positions))
            env.scene = types.SimpleNamespace(env_origins=torch.zeros(2, 3))
            env.episode = state.EpisodeState(2, "cpu")
            env.episode_length_buf = torch.tensor([1, 1])
            env.reset_buf = torch.zeros(2, dtype=torch.bool)
            env._touch = Mock(side_effect=AssertionError("No-contact reward read images"))
            env._tcp_world = lambda: torch.zeros(2, 3)
            env._previous_tcp = None
            env._previous_tcp_valid = torch.zeros(2, dtype=torch.bool)
            env._path_length = torch.zeros(2)
            env._first_contact_step = torch.full((2,), -1)
            env._completed, env.extras = [], {}
            env._episode_count = env._success_count = 0
            reward = env._get_rewards()
            expected = 5 * (1 - torch.tanh(positions.norm(dim=-1) / .15)) + torch.tensor([115., 0.])
            torch.testing.assert_close(reward, expected)
            self.assertEqual(set(env.extras["log"]), {"reward/reach", "reward/lift", "reward/success",
                                                    "reward/drop", "success_rate_cumulative"})
            self.assertEqual(env.extras["paper_episode_counts"], {"completed": 0, "successes": 0})
            env._touch.assert_not_called()
            rewards_by_modality.append(reward)
        for value in rewards_by_modality[1:]:
            torch.testing.assert_close(value, rewards_by_modality[0], rtol=0, atol=0)

    def test_p_observation_collection_has_no_sensor_dependency(self):
        cls = environment_class_without_isaac()
        env = object.__new__(cls)
        n = 2
        env.device, env.num_envs, env.common_step_counter = "cpu", n, 0
        env.cfg = types.SimpleNamespace(modality="P", reward_version=2, observation_space=protocol.observation_dims("P"))
        env.encoders = Mock(side_effect=AssertionError("P ran encoders"))
        env._touch = Mock(side_effect=AssertionError("P read touch images"))
        env.history = None
        env._feature_step, env._features = -1, None
        env._previous_tcp = None
        env._previous_tcp_valid = torch.zeros(n, dtype=torch.bool)
        env._tcp_world = lambda: torch.zeros(n, 3)
        env._body_idx = 0
        env._robot = types.SimpleNamespace(data=types.SimpleNamespace(
            joint_pos=torch.rand(n, 9), joint_vel=torch.rand(n, 9), body_link_pos_w=torch.rand(n, 9, 3),
            body_link_quat_w=torch.rand(n, 9, 4), body_link_lin_vel_w=torch.rand(n, 9, 3),
            body_link_ang_vel_w=torch.rand(n, 9, 3)))
        env._can = types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=torch.rand(n, 3),
            root_quat_w=torch.rand(n, 4), root_lin_vel_w=torch.rand(n, 3), root_ang_vel_w=torch.rand(n, 3)))
        env.scene = types.SimpleNamespace(env_origins=torch.zeros(n, 3))
        env.predictor = None
        obs = env._get_observations()["policy"]
        self.assertEqual(sum(value.shape[1] for value in obs.values()), 48)
        self.assertEqual(set(obs), set(protocol.observation_dims("P")))
        env._touch.assert_not_called()
        env.encoders.assert_not_called()
        runtime = bootstrap.offline_module("runtime")
        env.sim = types.SimpleNamespace(has_rtx_sensors=lambda: False, render=Mock())
        env.unwrapped = env
        runtime.warmup(env)
        env.sim.render.assert_not_called()

    def test_selective_encoder_sharing_and_restore(self):
        import torchvision.models
        encoders = bootstrap.offline_module("encoders")
        original = torchvision.models.resnet18
        with patch.object(torchvision.models, "resnet18", side_effect=lambda **kw: original(weights=None)):
            vp = encoders.SelectiveEncoders("VP")
            tp = encoders.SelectiveEncoders("TP")
            vtp = encoders.SelectiveEncoders("VTP")
        self.assertIsNone(vp.tactile)
        self.assertIsNone(tp.vision)
        self.assertEqual(artifacts.state_hash(tp.tactile.state_dict()), artifacts.state_hash(vtp.tactile.state_dict()))
        rgb, touch = torch.rand(1, 3, 224, 224), torch.rand(1, 4, 3, 96, 128)
        self.assertIsNone(vp(rgb, None, "Full")[1])
        self.assertIsNone(tp(None, touch, "Full")[0])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "encoders.pt"
            tp.save(path)
            restored = encoders.SelectiveEncoders("TP", artifact=path)
            torch.testing.assert_close(tp(None, touch, "Full")[1], restored(None, touch, "Full")[1])


class TerminalRewardTests(unittest.TestCase):
    def test_real_config_post_init_matches_all_modalities_and_keeps_old_versions(self):
        class Replaceable(types.SimpleNamespace):
            def replace(self, **values):
                return type(self)(**{**vars(self), **values})
        class Base:
            def __post_init__(self):
                pass
        tree = ast.parse((PACKAGE / "scene.py").read_text())
        original = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "PaperGraspCfg")
        post = next(node for node in original.body if isinstance(node, ast.FunctionDef) and node.name == "__post_init__")
        narrow = ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name="Cfg", bases=[ast.Name(id="Base", ctx=ast.Load())],
            keywords=[], body=[post], decorator_list=[])], type_ignores=[]))
        namespace = dict(Base=Base, OBJECTS=protocol.OBJECTS, observation_dims=protocol.observation_dims,
            settled_center_height=protocol.settled_center_height, CAN_RANDOM_CENTER_X=.58, CAN_RANDOM_CENTER_Y=0.,
            training_bounds=protocol.training_bounds, episode_steps=protocol.episode_steps,
            sim_utils=types.SimpleNamespace(CuboidCfg=Replaceable, CylinderCfg=Replaceable, PreviewSurfaceCfg=Replaceable))
        exec(compile(narrow, "actual_scene_post_init", "exec"), namespace)
        for version in (1, 2, 3, 4):
            for obj in protocol.OBJECTS:
                for modality in ("P", "VP", "TP", "VTP"):
                    cfg = namespace["Cfg"]()
                    cfg.object_name, cfg.modality, cfg.reward_version, cfg.evaluation = obj, modality, version, False
                    cfg.can = Replaceable(spawn=Replaceable(rigid_props={}, collision_props=Replaceable(rest_offset=.0005)),
                                          init_state=Replaceable(pos=(0., 0., 0.)))
                    cfg.box_floor = Replaceable(init_state=Replaceable(pos=(.5, 0., .0144)),
                        spawn=Replaceable(size=(.5, .5, .0288), collision_props=Replaceable(rest_offset=.0005)))
                    cfg.success_lift_delta = .035
                    cfg.sim, cfg.decimation = types.SimpleNamespace(dt=1/60), 1
                    cfg.reach_sigma, cfg.reach_weight, cfg.lift_weight, cfg.success_reward_weight = .15, 5., 15., 100.
                    cfg.__post_init__()
                    self.assertEqual(cfg.train_xy_bounds, protocol.training_bounds(version))
                    self.assertEqual(cfg.max_episode_steps, 150 if version == 4 else 200)
                    self.assertAlmostEqual(cfg.episode_length_s, cfg.max_episode_steps/60)
                    if version == 4:
                        self.assertAlmostEqual(cfg.can.init_state.pos[0], .5775)
                        self.assertAlmostEqual(cfg.can.init_state.pos[1], .0067)
                    self.assertEqual(cfg.observation_space, protocol.observation_dims(modality, version))
                    if version < 3:
                        self.assertEqual(cfg.success_height, protocol.OBJECTS[obj]["success_z"])
                        self.assertEqual((cfg.reach_weight, cfg.lift_weight, cfg.success_reward_weight), (5., 15., 100.))
                    else:
                        expected = {"Cube": .0548, "Cuboid": .0598, "Cylinder": .0648}[obj]
                        self.assertAlmostEqual(cfg.lift_reward_start_height, expected)
                        self.assertAlmostEqual(cfg.success_height - expected, .035)
                        self.assertEqual((cfg.reach_sigma, cfg.reach_weight, cfg.lift_weight, cfg.success_reward_weight),
                                         (.1, 2.5, 2.5, 1000.))
                        self.assertEqual(cfg.drop_after_success_penalty_weight, 0)
                        self.assertTrue(cfg.success_terminates_episode)

    def test_five_transition_hold_is_idempotent_bonus_once_and_partial_reset(self):
        episode = state.TerminalEpisodeState(2, "cpu")
        for step in range(4):
            for _ in range(3):
                episode.advance(torch.tensor([.1, .1]), .1, 5, step)
            self.assertEqual(episode.hold.tolist(), [step + 1, step + 1])
            self.assertFalse(episode.success.any())
            self.assertFalse(episode.take_success_bonus().any())
        episode.advance(torch.tensor([.1, .09]), .1, 5, 4)
        self.assertEqual(episode.success.tolist(), [True, False])
        self.assertEqual(episode.hold.tolist(), [5, 0])
        self.assertEqual(episode.take_success_bonus().tolist(), [True, False])
        self.assertFalse(episode.take_success_bonus().any())
        episode.reset([0])
        self.assertFalse(episode.success.any())
        episode.advance(torch.tensor([.1, .1]), .1, 5, 4)
        self.assertEqual(episode.hold.tolist(), [1, 0])
        self.assertFalse(episode.take_success_bonus().any())

    @staticmethod
    def make_environment(modality="P", count=3):
        cls = environment_class_without_isaac()
        env = object.__new__(cls)
        env.device, env.num_envs, env.common_step_counter = "cpu", count, 1
        env.cfg = types.SimpleNamespace(reward_version=3, modality=modality, ground_height=0.,
            success_height=.0948, success_hold_steps=5, lift_reward_start_height=.0598,
            reach_sigma=.1, reach_weight=2.5, lift_weight=2.5, success_reward_weight=1000.)
        env._robot = types.SimpleNamespace(data=types.SimpleNamespace(body_link_pos_w=torch.ones(count, 9, 3)))
        env.scene = types.SimpleNamespace(env_origins=torch.tensor([[0., 0., 2.]]).repeat(count, 1))
        positions = env.scene.env_origins.clone()
        positions[:, 2] += .0948
        env._can = types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=positions))
        env.episode = state.TerminalEpisodeState(count, "cpu")
        env.episode_length_buf = torch.ones(count, dtype=torch.long)
        env._touch = Mock(side_effect=AssertionError("Terminal reward read images"))
        env._tcp_world = lambda: positions - torch.tensor([.1, 0., 0.])
        env._previous_tcp = None
        env._previous_tcp_valid = torch.zeros(count, dtype=torch.bool)
        env._path_length = torch.zeros(count)
        env._first_contact_step = torch.full((count,), -1)
        env._trials = protocol.schedule800()[:count]
        env._completed, env.extras = [], {}
        env._episode_count = env._success_count = 0
        return env

    def test_actual_reward_four_modalities_same_frame_success_collision_and_timeout(self):
        for modality in ("P", "VP", "TP", "VTP"):
            env = self.make_environment(modality)
            env.episode.hold[0] = 4
            env._can.data.root_pos_w[1:, 2] = 2.0598
            env._robot.data.body_link_pos_w[1, 0, 2] = -.01
            env.episode_length_buf.fill_(200)
            env.reset_terminated, env.reset_time_outs = env._get_dones()
            env._get_dones()  # Same transition must not advance the hold again.
            self.assertEqual(env.episode.hold.tolist(), [5, 0, 0])
            self.assertEqual(env.reset_terminated.tolist(), [True, True, False])
            self.assertEqual(env.reset_time_outs.tolist(), [False, False, True])
            env.reset_buf = env.reset_terminated | env.reset_time_outs
            rewards = env._get_rewards()
            reach = 2.5 * (1 - torch.tanh(torch.tensor(1.)))
            torch.testing.assert_close(rewards, torch.tensor([1002.5, 0., 0.]) + reach)
            env._touch.assert_not_called()
            rows = env.pop_completed()
            self.assertEqual([row["termination_reason"] for row in rows], ["success", "collision", "timeout"])
            self.assertEqual(env.extras["paper_episode_counts"], {"completed": 3, "successes": 1})
            self.assertEqual(set(env.extras["log"]), {"reward/reach", "reward/lift", "reward/success", "success_rate_cumulative"})
            env.episode.reset([0, 1, 2])
            self.assertEqual(rows[0]["success"], 1)
            self.assertAlmostEqual(rows[0]["max_height"], .0948, places=6)

    def test_actual_reward_no_early_success_then_one_thousand_on_fifth_step(self):
        env = self.make_environment(count=1)
        for step in range(1, 6):
            env.common_step_counter = step
            env.episode_length_buf.fill_(step)
            env.reset_terminated, env.reset_time_outs = env._get_dones()
            env.reset_buf = env.reset_terminated | env.reset_time_outs
            reward = env._get_rewards()
            self.assertEqual(bool(env.reset_terminated[0]), step == 5)
            self.assertEqual(float(env.extras["log"]["reward/success"]), 1000. if step == 5 else 0.)
            self.assertLess(float(reward[0]), 1006. if step == 5 else 6.)
        self.assertEqual(env.pop_completed()[0]["episode_steps"], 5)


class TensorStateTests(unittest.TestCase):
    def test_history_partial_reset_and_idempotent_observations(self):
        history = state.TactileHistory(2, "cpu")
        features = torch.rand(2, 4, 256)
        first = history.update(features, 0).clone()
        torch.testing.assert_close(first[:, :, 0], features)
        torch.testing.assert_close(first[:, :, -1], features)
        torch.testing.assert_close(history.update(features + 9, 0), first)
        history.update(features + 1, 1)
        history.reset([0])
        result = history.update(features + 2, 1)
        torch.testing.assert_close(result[0], (features[0] + 2)[:, None].expand(-1, 10, -1))
        torch.testing.assert_close(result[1, :, -1], features[1] + 1)

    def test_terminal_frame_success_is_saved_before_reset(self):
        cls = environment_class_without_isaac()
        env = object.__new__(cls)
        env.device, env.num_envs = "cpu", 1
        env.cfg = types.SimpleNamespace(ground_height=0., success_height=.1, success_hold_steps=5,
            reach_sigma=.15, lift_reward_start_height=.05, reach_weight=5., lift_weight=15.,
            success_reward_weight=100., tactile_contact_area_threshold=.01,
            tactile_inner_contact_reward_weight=1., tactile_down_contact_reward_weight=1.,
            drop_after_success_penalty_weight=150.)
        env._robot = types.SimpleNamespace(data=types.SimpleNamespace(body_link_pos_w=torch.ones(1, 9, 3)))
        env._can = types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=torch.tensor([[0., 0., .2]])))
        env.scene = types.SimpleNamespace(env_origins=torch.zeros(1, 3))
        env.episode = state.EpisodeState(1, "cpu")
        env.episode.hold.fill_(4)
        env.episode_length_buf = torch.tensor([199])
        terminated, truncated = env._get_dones()
        self.assertFalse(terminated.item())
        self.assertFalse(truncated.item())
        env.episode_length_buf.fill_(200)
        env.reset_terminated, env.reset_time_outs = env._get_dones()
        env.reset_buf = env.reset_terminated | env.reset_time_outs
        env._touch = lambda: (None, torch.zeros(1, 4))
        env._tcp_world = lambda: torch.zeros(1, 3)
        env._previous_tcp = None
        env._previous_tcp_valid = torch.zeros(1, dtype=torch.bool)
        env._path_length = torch.zeros(1)
        env._first_contact_step = torch.full((1,), -1)
        env._trials = [protocol.schedule800()[0]]
        env._completed, env.extras = [], {}
        env._episode_count = env._success_count = 0
        rewards = env._get_rewards()
        self.assertEqual(env.extras["paper_episode_counts"], {"completed": 1, "successes": 1})
        env.episode.reset([0])
        completed = env.pop_completed()
        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0]["success"], 1)
        self.assertEqual(completed[0]["terminated"], 0)
        self.assertEqual(completed[0]["truncated"], 1)
        self.assertEqual(completed[0]["episode_steps"], 200)
        self.assertAlmostEqual(completed[0]["max_height"], .2, places=6)
        self.assertGreater(rewards.item(), 100)
        env._robot.data.body_link_pos_w[0, 0, 2] = -.01
        env.episode_length_buf.fill_(20)
        term, trunc = env._get_dones()
        self.assertTrue(term.item())
        self.assertFalse(trunc.item())
        env.reset_terminated, env.reset_time_outs = term, trunc
        env.reset_buf = term | trunc
        env._get_rewards()
        self.assertEqual(env.extras["paper_episode_counts"], {"completed": 1, "successes": 0})
        env.reset_buf.zero_()
        env._get_rewards()
        self.assertEqual(env.extras["paper_episode_counts"], {"completed": 0, "successes": 0})


class ModelTests(unittest.TestCase):
    def test_compact_baselines_ignore_privileged_and_absent_modalities(self):
        for modality in ("P", "VP"):
            obs_space, action_space = spaces(protocol.observation_dims(modality))
            actor = models.StateBaselineActor(obs_space, action_space, "cpu", modality=modality)
            obs = sample_obs()
            allowed = protocol.TaskSpec("Cuboid", modality).actor_keys
            changed = {key: value if key in allowed else value + 100 for key, value in obs.items()}
            torch.testing.assert_close(actor.compute({"states": obs})[0],
                                       actor.compute({"states": changed})[0], rtol=0, atol=0)

    def test_actor_cannot_read_forbidden_inputs(self):
        obs_space, action_space = spaces()
        obs = sample_obs()
        for modality in ("P", "VP", "TP", "VTP"):
            actor = models.PaperActor(obs_space, action_space, "cpu", modality=modality)
            actor.train()
            allowed = protocol.TaskSpec("Cuboid", modality).actor_keys
            changed = {key: value.clone() if key in allowed else value + 100 for key, value in obs.items()}
            before = actor.compute({"states": obs})
            after = actor.compute({"states": changed})
            torch.testing.assert_close(before[0], after[0], rtol=0, atol=0, msg=modality)
            if modality == "VTP":
                self.assertNotEqual(before[2]["aux_loss"].item(), after[2]["aux_loss"].item())
                before[2]["aux_loss"].backward()
                self.assertGreater(actor.occlusion_head[1].weight.grad.abs().sum().item(), 0)

    def test_common_gru_and_critic_inputs(self):
        obs_space, action_space = spaces()
        torch.manual_seed(42)
        tp = models.PaperActor(obs_space, action_space, "cpu", modality="TP")
        torch.manual_seed(42)
        vtp = models.PaperActor(obs_space, action_space, "cpu", modality="VTP")
        for key, value in tp.tactile_grus.state_dict().items():
            torch.testing.assert_close(value, vtp.tactile_grus.state_dict()[key])
        critic = models.PaperCritic(obs_space, action_space, "cpu")
        obs = sample_obs()
        changed = {k: v if k in protocol.CRITIC_DIMS else v + 99 for k, v in obs.items()}
        torch.testing.assert_close(critic.compute({"states": obs})[0], critic.compute({"states": changed})[0])

    def test_probability_units_survive_normalization(self):
        from skrl.utils.spaces.torch import flatten_tensorized_space
        obs_space, _ = spaces()
        obs = sample_obs(4)
        tensor = flatten_tensorized_space(obs)
        scaler = models.PaperStateScaler(obs_space, device="cpu")
        result = models.observations(scaler(tensor, train=True), obs_space)
        torch.testing.assert_close(obs["aux_occlusion_gt"], result["aux_occlusion_gt"])
        torch.testing.assert_close(obs["tactile_contact_ratio"], result["tactile_contact_ratio"])

    def test_frozen_encoder_restore_and_invalid_artifact(self):
        import torchvision.models
        encoders = bootstrap.offline_module("encoders")
        native_resnet = torchvision.models.resnet18
        # Exercise the real architecture without downloading ImageNet weights in an offline test.
        with patch.object(torchvision.models, "resnet18", side_effect=lambda **kw: native_resnet(weights=None)):
            first = encoders.FrozenEncoders()
        rgb, touch = torch.rand(1, 3, 224, 224), torch.rand(1, 4, 3, 96, 128)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "encoder.pt"
            first.save(path)
            restored = encoders.FrozenEncoders(artifact=path)
            for profile in ("Full", "Downsample32"):
                for before, after in zip(first(rgb, touch, profile), restored(rgb, touch, profile)):
                    torch.testing.assert_close(before, after, rtol=0, atol=0)
            payload = torch.load(path, weights_only=True)
            payload["state_hash"] = "invalid"
            torch.save(payload, path)
            with self.assertRaises(ValueError):
                encoders.FrozenEncoders(artifact=path)


class ArtifactTests(unittest.TestCase):
    def test_bbox_annotations_fail_instead_of_falling_back(self):
        bbox = bootstrap.offline_module("bbox")
        reader = object.__new__(bbox.BBoxReader)
        record = {"data": [{"occlusionRatio": .25}],
                  "info": {"primPaths": ["/World/envs/env_0/can"]}}
        reader.records = [(0, types.SimpleNamespace(get_data=lambda: record), "product")]
        self.assertEqual(reader.read({0: (.54, -.12)}), {0: .25})
        record["data"][0]["occlusionRatio"] = float("nan")
        with self.assertRaises(ValueError):
            reader.read({0: (.54, -.12)})
        record["info"]["primPaths"] = []
        with self.assertRaises(RuntimeError):
            reader.read({0: (.54, -.12)})

    def test_predictor_pipeline_training_only_normalization(self):
        script_spec = importlib.util.spec_from_file_location("paper_predictor_cli",
            REPO / "scripts/paper_grasping/train_occlusion_predictor.py")
        script = importlib.util.module_from_spec(script_spec)
        with patch.dict(sys.modules, {"_bootstrap": bootstrap}):
            script_spec.loader.exec_module(script)
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "random_positions.csv"
            rows = [dict(grid_index=i, x=.54 + i * .001, y=-.1 + i * .002,
                         occlusion_ratio=i / 40) for i in range(40)]
            evaluation.write_csv(csv_path, rows)
            artifacts.write_json(csv_path.with_suffix(".json"), dict(kind="random_positions", rows=40,
                csv_sha256=artifacts.file_hash(csv_path), code=artifacts.code_identity(),
                scene_hash="scene", object_name="Cube", label="bbox"))
            args = types.SimpleNamespace(csv=str(csv_path), output=None, epochs=2, batch_size=16,
                                         patience=2, lr=1e-3, seed=42, threads=2)
            script.train(args)
            payload = torch.load(Path(tmp) / "predictor.pt", weights_only=True)
            self.assertEqual({k: len(v) for k, v in payload["splits"].items()},
                             {"train": 28, "validation": 6, "test": 6})
            train_x = torch.tensor([[rows[i]["x"], rows[i]["y"]] for i in payload["splits"]["train"]])
            torch.testing.assert_close(payload["state_dict"]["mean"], train_x.mean(0))
            torch.testing.assert_close(payload["state_dict"]["std"], train_x.std(0))
            loaded = occlusion.XYOcclusion.load(Path(tmp) / "predictor.pt", "scene", "Cube", "cpu")
            self.assertEqual(loaded(torch.rand(2, 2)).shape, (2, 1))

    def test_predictor_missing_mismatch_and_exact_restore(self):
        model = occlusion.XYOcclusion()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictor.pt"
            with self.assertRaises(FileNotFoundError):
                occlusion.XYOcclusion.load(path, "scene", "Cube", "cpu")
            torch.save(dict(version=1, object_name="Cube", scene_hash="scene", state_dict=model.state_dict(),
                            state_hash=artifacts.state_hash(model.state_dict()), code=artifacts.code_identity()), path)
            loaded = occlusion.XYOcclusion.load(path, "scene", "Cube", "cpu")
            x = torch.rand(3, 2)
            torch.testing.assert_close(loaded(x), model(x))
            with self.assertRaises(ValueError):
                occlusion.XYOcclusion.load(path, "scene", "Cylinder", "cpu")
            with self.assertRaises(ValueError):
                occlusion.XYOcclusion.load(path, "other", "Cube", "cpu")

    def test_strict_run_and_checkpoint_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "params").mkdir()
            (run / "checkpoints").mkdir()
            f = run / "params/config.json"
            f.write_text("{}")
            manifest = dict(version=protocol.VERSION, reward_protocol=protocol.REWARD_PROTOCOLS[protocol.VERSION],
                            task_id="paper", code=artifacts.code_identity(),
                            files={"params/config.json": artifacts.file_hash(f)})
            artifacts.write_json(run / "params/manifest.json", manifest)
            checkpoint = run / "checkpoints/agent.pt"
            digest = torch.tensor(list(bytes.fromhex(artifacts.json_hash(manifest))), dtype=torch.uint8)
            torch.save({"paper_manifest": {"digest": digest}}, checkpoint)
            self.assertEqual(artifacts.load_run(checkpoint, "paper")[1], manifest)
            with self.assertRaises(ValueError):
                artifacts.load_run(checkpoint, "legacy")
            torch.save({}, checkpoint)
            with self.assertRaises(ValueError):
                artifacts.load_run(checkpoint, "paper")
            f.write_text('{"changed":true}')
            with self.assertRaises(ValueError):
                artifacts.load_run(checkpoint, "paper")

    def test_reward_protocols_cannot_share_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "params").mkdir()
            (run / "checkpoints").mkdir()
            checkpoint = run / "checkpoints/agent.pt"
            old_task = "TacEx-Paper-P-Drawer-Occlusion-Cuboid-v0"
            new_task = old_task[:-1] + "1"
            manifest = dict(version=1, task_id=old_task, code=artifacts.code_identity(), files={})
            artifacts.write_json(run / "params/manifest.json", manifest)
            digest = torch.tensor(list(bytes.fromhex(artifacts.json_hash(manifest))), dtype=torch.uint8)
            torch.save({"paper_manifest": {"digest": digest}}, checkpoint)
            self.assertEqual(artifacts.load_run(checkpoint, old_task)[1], manifest)
            with self.assertRaisesRegex(ValueError, "task/version mismatch"):
                artifacts.load_run(checkpoint, new_task)
            manifest.update(version=2, task_id=new_task, reward_protocol="optical_contact_v1")
            artifacts.write_json(run / "params/manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "no-contact-reward protocol"):
                artifacts.load_run(checkpoint, new_task)

    def test_all_four_protocol_versions_restore_only_their_own_tasks(self):
        compatibility = bootstrap.offline_module("compatibility")
        with self.assertWarns(UserWarning):
            artifacts.verify_code({"files": compatibility.BEFORE_TERMINAL_REWARD})
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "params").mkdir()
            (run / "checkpoints").mkdir()
            checkpoint = run / "checkpoints/agent.pt"
            tasks = [protocol.TaskSpec("Cuboid", "P", reward_version=version).task_id for version in (1, 2, 3, 4)]
            for version, task in enumerate(tasks, 1):
                manifest = dict(version=version, task_id=task, reward_protocol=protocol.REWARD_PROTOCOLS[version],
                                code=artifacts.code_identity(), files={})
                artifacts.write_json(run / "params/manifest.json", manifest)
                digest = torch.tensor(list(bytes.fromhex(artifacts.json_hash(manifest))), dtype=torch.uint8)
                torch.save({"paper_manifest": {"digest": digest}}, checkpoint)
                self.assertEqual(artifacts.load_run(checkpoint, task)[1], manifest)
                for other in tasks:
                    if other != task:
                        with self.assertRaisesRegex(ValueError, "task/version mismatch"):
                            artifacts.load_run(checkpoint, other)

    def test_ppo_update_and_periodic_checkpoint_identity(self):
        runtime = bootstrap.offline_module("runtime")
        from skrl.utils.spaces.torch import flatten_tensorized_space
        for modality, compact in (("P", False), ("VTP", False), ("P", True), ("VP", True)):
            dims = protocol.observation_dims(modality) if compact else protocol.OBS_DIMS
            obs_space, action_space = spaces(dims)
            wrapped = types.SimpleNamespace(observation_space=obs_space, action_space=action_space,
                                            device="cpu", num_envs=2, num_agents=1)
            cfg = runtime.agent_configuration(modality)
            cfg["console"] = {"reward_log_interval": 2}
            cfg["agent"].update(rollouts=4, mini_batches=2, learning_epochs=1)
            cfg["agent"]["experiment"].update(write_interval=0, checkpoint_interval=0)
            agent = runtime.build_agent(wrapped, cfg, training=True, manifest={"test": True})
            console_lines = []
            agent.reward_console.writer = console_lines.append
            if compact:
                self.assertEqual(agent.policy.num_observations, sum(dims.values()))
            agent.init(trainer_cfg={"timesteps": 4})
            agent.set_running_mode("train")
            for step in range(4):
                obs = flatten_tensorized_space(sample_obs(dims=dims))
                with torch.no_grad():
                    actions, _, _ = agent.act(obs, step, 4)
                agent.record_transition(obs, actions, torch.ones(2, 1), obs,
                                        torch.zeros(2, 1, dtype=torch.bool),
                                        torch.zeros(2, 1, dtype=torch.bool), {}, step, 4)
                agent.post_interaction(step, 4)
            self.assertEqual(int(agent.paper_identity.completed_steps), 4)
            self.assertEqual(len(console_lines), 2)
            self.assertIn("step=4/4 window_steps=2 reward_mean=1.0000", console_lines[-1])
            with tempfile.TemporaryDirectory() as tmp:
                agent.experiment_dir = tmp
                (Path(tmp) / "checkpoints").mkdir()
                agent.write_checkpoint(4, 4)
                payload = torch.load(Path(tmp) / "checkpoints/agent_4.pt", weights_only=False)
                self.assertEqual(bytes(payload["paper_manifest"]["digest"].tolist()).hex(),
                                 artifacts.json_hash({"test": True}))

    def test_resume_uses_remaining_budget(self):
        runtime = bootstrap.offline_module("runtime")
        obs_space, action_space = spaces()
        wrapped = types.SimpleNamespace(observation_space=obs_space, action_space=action_space,
                                        device="cpu", num_envs=2, num_agents=1)
        cfg = runtime.agent_configuration("P")
        cfg["agent"].update(rollouts=4, mini_batches=2, learning_epochs=1)
        cfg["agent"]["experiment"].update(write_interval=0, checkpoint_interval=0)
        agent = runtime.build_agent(wrapped, cfg, training=True, manifest={"test": True})
        trainer = runtime.make_trainer(wrapped, agent, timesteps=256, start=200)
        self.assertEqual(len(range(trainer.initial_timestep, trainer.timesteps)), 56)


class Wide150Tests(unittest.TestCase):
    def test_expanded_grid_schedule_rounds_and_uneven_lanes(self):
        grid = protocol.evaluation_grid()
        self.assertEqual((len(grid), len({(x,y) for _,x,y in grid})), (1300,1300))
        self.assertEqual((grid[0],grid[-1]), ((0,.515,-.12),(1299,.640,.125)))
        self.assertEqual(protocol.evaluation_grid(3), protocol.grid800())
        self.assertEqual(protocol.schedule_for_version(2,42,3), protocol.schedule800(2,42))
        for version in (1,2,3):
            self.assertEqual(protocol.training_bounds(version), protocol.LEGACY_TRAIN_BOUNDS)
            self.assertEqual(protocol.episode_steps(version),200)
        self.assertEqual(protocol.training_bounds(),(.515,.640,-.1192,.1326))
        self.assertEqual(protocol.episode_steps(),150)
        schedule=protocol.schedule_for_version(2,73)
        self.assertEqual(schedule[1300]['grid_index'],0)
        self.assertEqual(schedule[1300]['reset_seed'],1373)
        lanes=protocol.TrialLanes(schedule,128)
        active=[lanes.next(i) for i in range(128)]
        ages=[0]*128; seen=[]
        while any(row is not None for row in active):
            for i,row in enumerate(active):
                if row is None:
                    continue
                ages[i]+=1
                if ages[i] >= row['trial_index']%7+1:
                    seen.append(row['trial_index']);active[i]=lanes.next(i);ages[i]=0
        self.assertEqual(sorted(seen),list(range(2600)))
        self.assertEqual(len(set(seen)),2600)

    def test_1300_aggregation_and_strict_grid_labels(self):
        schedule=protocol.schedule_for_version(2)
        rows=[{**r,'success':int(r['grid_index']%2==0),'initial_occlusion':None} for r in schedule]
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)
            evaluation.aggregate(rows,schedule,output,{'spec':{'reward_version':4}})
            summary=json.loads((output/'summary.json').read_text())
            self.assertEqual((summary['trials'],summary['successes']),(2600,1300))
            self.assertTrue((output/'grid1300_summary.csv').is_file())
            self.assertFalse((output/'grid800_summary.csv').exists())
            labels=[dict(grid_index=i,x=x,y=y,occlusion_ratio=.3) for i,x,y in protocol.grid1300()]
            path=output/'grid1300.csv';evaluation.write_csv(path,labels)
            meta=dict(scene_hash='new-scene',object_name='Cuboid',kind='grid1300',
                      csv_sha256=artifacts.file_hash(path),code=artifacts.code_identity())
            artifacts.write_json(path.with_suffix('.json'),meta)
            self.assertEqual(len(evaluation.load_grid_labels(path,'new-scene','Cuboid',4)),1300)
            with self.assertRaisesRegex(ValueError,'does not match'):
                evaluation.load_grid_labels(path,'new-scene','Cuboid',3)
            with self.assertRaisesRegex(ValueError,'does not match'):
                evaluation.load_grid_labels(path,'old-scene','Cuboid',4)
            with self.assertRaisesRegex(ValueError,'Incomplete evaluation'):
                evaluation.aggregate(rows[:-1],schedule,output,{'spec':{'reward_version':4}})

    def test_four_modalities_150th_frame_success_collision_and_timeout(self):
        for modality in ('P','VP','TP','VTP'):
            env=TerminalRewardTests.make_environment(modality)
            env.cfg.reward_version=4
            env._trials=protocol.schedule_for_version()[:3]
            env._can.data.root_pos_w[:,2]=2.0598
            env.episode_length_buf.fill_(149)
            term,trunc=env._get_dones()
            self.assertFalse(term.any());self.assertFalse(trunc.any())
            env.common_step_counter+=1
            env._can.data.root_pos_w[0,2]=2.0948
            env.episode.hold[0]=4
            env._robot.data.body_link_pos_w[1,0,2]=-.01
            env.episode_length_buf.fill_(150)
            env.reset_terminated,env.reset_time_outs=env._get_dones()
            self.assertEqual(env.reset_terminated.tolist(),[True,True,False])
            self.assertEqual(env.reset_time_outs.tolist(),[False,False,True])
            env.reset_buf=env.reset_terminated|env.reset_time_outs
            env._get_rewards()
            rows=env.pop_completed()
            self.assertEqual([r['episode_steps'] for r in rows],[150]*3)
            self.assertEqual([r['termination_reason'] for r in rows],['success','collision','timeout'])
            self.assertEqual(env.extras['paper_episode_counts'],{'completed':3,'successes':1})


if __name__ == "__main__":
    unittest.main(verbosity=2)
