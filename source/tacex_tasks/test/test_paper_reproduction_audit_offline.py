"""Small CPU checks of actual-input capture ordering and comparison semantics."""

import ast
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "paper_reproduction_audit", REPO / "scripts/diagnostics/paper_reproduction_audit.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class AuditChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def capture(self, name, *, observation_delta=0., mean_delta=0., critic_delta=0., num_envs=2):
        # The synthetic terminal state is replaced by a reset state after rewards.
        # A correct recorder must retain 7, rather than the reset state's 99.
        state = torch.zeros(num_envs, 3)
        calls = []

        def compute(inputs, role=""):
            calls.append("policy")
            return inputs["states"][:, :1] + mean_delta

        def rewards():
            calls.append("rewards")
            return torch.ones(num_envs)

        base = SimpleNamespace(
            scene=SimpleNamespace(env_origins=torch.zeros(num_envs, 3)),
            _trials=[dict(grid_index=49)]*num_envs,
            episode_length_buf=torch.zeros(num_envs, dtype=torch.long), common_step_counter=0,
            _trajectory_state=lambda phase: {f"object_pos_{phase}": state},
            third_person_camera=None, _baseline=None,
            _robot=SimpleNamespace(data=SimpleNamespace(joint_pos_target=torch.full((num_envs, 9), 5.))),
            _get_rewards=rewards, processed_actions=torch.zeros(num_envs, 5),
            episode=SimpleNamespace(success=torch.zeros(num_envs, dtype=torch.bool),
                                    hold=torch.zeros(num_envs, dtype=torch.long)),
            reset_terminated=torch.zeros(num_envs, dtype=torch.bool),
            reset_time_outs=torch.zeros(num_envs, dtype=torch.bool))
        agent = SimpleNamespace(policy=SimpleNamespace(compute=compute))
        space = SimpleNamespace(spaces={"proprio_obs": SimpleNamespace(shape=(1,)),
                                       "critic_can_pos": SimpleNamespace(shape=(1,))})
        metadata = dict(task_id="task", checkpoint_sha256="checkpoint", encoder_sha256="encoder",
                        scene_hash="scene", scaler_sha256="scaler", actor_keys=["proprio_obs"],
                        control_dt_s=1/60, action_scales=[.05]*4+[1], num_envs=num_envs,
                        environment_seed=43, schedule_seed=42)
        directory = Path(self.temp.name)/name
        recorder = audit.DecisionAudit(directory, base, agent, space, lane=0,
                                        grid_index=49, metadata=metadata)
        # Sorted flatten order is critic then proprio.
        states = torch.tensor([[critic_delta, observation_delta]]).repeat(num_envs, 1)
        before_rng = torch.get_rng_state().clone()
        recorder.before_decision(states)
        normalized = states + 1
        agent.policy.compute({"states": normalized})
        recorder.after_decision({"mean_actions": torch.zeros(num_envs, 5)+mean_delta})
        state.fill_(7)
        base.reset_time_outs.fill_(True)
        result = base._get_rewards()
        state.fill_(99)
        recorder.close()
        recorder.close()
        self.assertEqual(calls, ["policy", "rewards"])
        self.assertTrue(torch.equal(torch.get_rng_state(), before_rng))
        self.assertTrue(torch.equal(result, torch.ones(num_envs)))
        self.assertIs(agent.policy.compute, compute)
        self.assertIs(base._get_rewards, rewards)
        return directory

    def test_capture_keeps_actual_normalized_input_and_pre_reset_terminal_state(self):
        path = self.capture("capture")
        metadata, values = audit.read_capture(path)
        self.assertTrue(metadata["complete"])
        np.testing.assert_array_equal(values["object_pos_before"], [[0, 0, 0]])
        np.testing.assert_array_equal(values["object_pos_after"], [[7, 7, 7]])
        np.testing.assert_array_equal(values["normalized_observation"], [[1, 1]])
        np.testing.assert_array_equal(values["joint_position_targets"], np.full((1, 9), 5.))

    def test_comparison_allows_environment_count_change_and_marks_actual_actor_keys(self):
        left = self.capture("left", num_envs=2)
        right = self.capture("right", num_envs=1, observation_delta=.1, critic_delta=10)
        report = audit.compare_captures(left, right)
        self.assertEqual(report["configuration_differences"]["num_envs"], [2, 1])
        raw = report["observations"]["raw_observation"]
        self.assertTrue(raw["proprio_obs"]["read_by_actor"])
        self.assertFalse(raw["critic_can_pos"]["read_by_actor"])
        self.assertEqual(raw["proprio_obs"]["first_difference_step"], 1)

    def test_incompatible_scaler_and_tampered_arrays_are_rejected(self):
        left, right = self.capture("left"), self.capture("right")
        path = right/"metadata.json"
        metadata = json.loads(path.read_text())
        metadata["scaler_sha256"] = "different"
        path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "scaler"):
            audit.compare_captures(left, right)
        with (left/"audit.npz").open("ab") as stream:
            stream.write(b"tampered")
        with self.assertRaisesRegex(ValueError, "tampered"):
            audit.read_capture(left)

    def test_mean_difference_is_reported_even_when_terminal_result_matches(self):
        left, right = self.capture("left"), self.capture("right", mean_delta=.2)
        report = audit.compare_captures(left, right)
        self.assertEqual(report["fields"]["mean_actions"]["first_difference_step"], 1)
        self.assertEqual(report["results"]["left"]["success"], report["results"]["right"]["success"])

    def test_playback_does_not_override_restored_environment_seed_with_schedule_seed(self):
        tree = ast.parse((REPO/"scripts/diagnostics/play_paper_positions.py").read_text())
        play = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "play")
        assigned = [target for node in ast.walk(play) if isinstance(node, ast.Assign) for target in node.targets]
        self.assertFalse(any(isinstance(target, ast.Attribute) and target.attr == "seed"
                             and isinstance(target.value, ast.Name) and target.value.id == "cfg"
                             for target in assigned))


if __name__ == "__main__":
    unittest.main()
