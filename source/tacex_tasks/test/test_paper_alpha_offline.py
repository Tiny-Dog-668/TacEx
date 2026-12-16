"""CPU checks for passive, reset-safe VTP gate recording."""

from copy import deepcopy
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import test_paper_grasping_offline as base

alpha = base.bootstrap.offline_module("alpha_recording")
runtime = base.bootstrap.offline_module("runtime")


def metadata():
    return dict(task_id="TacEx-Paper-VTP-Downsample32-Drawer-Occlusion-Cuboid-v3",
                success_definition={"max_episode_steps": 150})


def diagnostics(steps, values=None):
    n = len(steps)
    outputs = dict(alpha_values=torch.tensor(values if values is not None else [.2]*n)[:, None],
                   occlusion_pred_values=torch.full((n, 1), .7),
                   alpha_tactile_contact_values=torch.full((n, 4), .03))
    return alpha.decision_diagnostics(outputs, torch.tensor(steps), torch.full((n,), .06))


def completed(trial, steps, success=0):
    return {**trial, "episode_steps": steps, "success": success, "terminated": success,
            "truncated": 1-success, "termination_reason": "success" if success else "timeout",
            "initial_occlusion": .9}


class AlphaTests(unittest.TestCase):
    def test_per_environment_values_and_first_decision_time(self):
        schedule = base.protocol.schedule_for_version()[:2]
        with tempfile.TemporaryDirectory() as tmp:
            recorder = alpha.AlphaRecorder(tmp, metadata(), schedule, control_dt=1/60)
            recorder.record(schedule, diagnostics([0, 0], [.2, .8]))
            result = recorder.finalize([completed(t, 1, i) for i, t in enumerate(schedule)])
            recorder.close()
            with (Path(tmp)/"alpha_steps.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(r["trial_index"]) for r in rows], [0, 1])
            np.testing.assert_allclose([float(r["alpha"]) for r in rows], [.2, .8])
            np.testing.assert_allclose([float(r["cross_weight"]) for r in rows], [.8, .2])
            self.assertTrue(all(float(r["time_before_s"]) == 0 for r in rows))
            self.assertTrue(all(abs(float(r["contact_left_down"])-.03) < 1e-7 for r in rows))
            self.assertEqual((result["frames"], result["trials"]), (2, 2))

    def test_async_reset_round_ids_and_exhausted_tail(self):
        schedule = base.protocol.schedule_for_version()[:3]
        schedule[2].update(trial_index=1300, round_index=1)
        with tempfile.TemporaryDirectory() as tmp:
            recorder = alpha.AlphaRecorder(tmp, metadata(), schedule, control_dt=1/60)
            recorder.record(schedule[:2], diagnostics([0, 0], [.1, .2]))
            recorder.record([schedule[2], schedule[1]], diagnostics([0, 1], [.3, .4]))
            recorder.record([schedule[2], None], diagnostics([1, 0], [.5, .99]))
            recorder.record([None, None], diagnostics([0, 0]))
            rows = [completed(schedule[1], 2), completed(schedule[0], 1, 1), completed(schedule[2], 2)]
            result = recorder.finalize(rows); recorder.close()
            self.assertEqual(result["frames"], 5)
            with (Path(tmp)/"alpha_trials.csv").open() as stream:
                saved = {int(r["trial_index"]): r for r in csv.DictReader(stream)}
            self.assertAlmostEqual(float(saved[1300]["alpha_mean"]), .4, places=6)
            self.assertAlmostEqual(float(saved[1]["alpha_last"]), .4, places=6)
            self.assertEqual(int(saved[0]["success"]), 1)
            self.assertEqual(int(saved[1300]["round_index"]), 1)

    def test_invalid_outputs_and_values_fail_explicitly(self):
        with self.assertRaisesRegex(ValueError, "no VTP"):
            alpha.decision_diagnostics({}, torch.zeros(1), torch.zeros(1))
        trial = base.protocol.schedule_for_version()[:1]
        for key, value in [("alpha", np.array([[1.1]])), ("occlusion_prediction", np.array([[np.nan]])),
                           ("contact_ratio", np.ones((1, 3)))]:
            with self.subTest(key=key), tempfile.TemporaryDirectory() as tmp:
                recorder = alpha.AlphaRecorder(tmp, metadata(), trial, control_dt=1/60)
                data = diagnostics([0]); data[key] = value
                with self.assertRaises(ValueError): recorder.record(trial, data)
                recorder.close()

    def test_missing_terminal_and_duplicate_steps_cannot_mark_complete(self):
        trial = base.protocol.schedule_for_version()[:1]
        with tempfile.TemporaryDirectory() as tmp:
            recorder = alpha.AlphaRecorder(tmp, metadata(), trial, control_dt=1/60)
            recorder.record(trial, diagnostics([0]))
            with self.assertRaisesRegex(ValueError, "episode steps"):
                recorder.record(trial, diagnostics([0]))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                recorder.finalize([])
            with self.assertRaisesRegex(ValueError, "episode length"):
                recorder.finalize([completed(trial[0], 2)])
            self.assertFalse((Path(tmp)/"alpha_summary.json").exists())
            recorder.close()

    def test_actual_agent_outputs_no_extra_forward_rng_or_scaler_update(self):
        dims = base.protocol.observation_dims("VTP", 4)
        space, actions = base.spaces(dims)
        env = type("Env", (), dict(observation_space=space, action_space=actions, device="cpu", num_envs=2))()
        agent = runtime.build_agent(env, runtime.agent_configuration("VTP"), training=False,
                                    manifest={"spec": {"modality": "VTP", "policy_variant": "default"}})
        agent.init(trainer_cfg={"timesteps": 1}); agent.set_running_mode("eval"); agent.set_mode("eval")
        from skrl.utils.spaces.torch import flatten_tensorized_space
        states = flatten_tensorized_space(base.sample_obs(2, dims))
        with patch.object(agent.policy, "compute", wraps=agent.policy.compute) as forward:
            with torch.inference_mode(): _, _, outputs = agent.act(states, 0, 1)
            expected = outputs["mean_actions"].clone()
            scaler = deepcopy(agent._state_preprocessor.state_dict())
            rng = torch.get_rng_state().clone()
            fields = alpha.decision_diagnostics(outputs, torch.zeros(2), torch.full((2,), .06))
            with tempfile.TemporaryDirectory() as tmp:
                schedule = base.protocol.schedule_for_version()[:2]
                recorder = alpha.AlphaRecorder(tmp, metadata(), schedule, control_dt=1/60)
                recorder.record(schedule, fields); recorder.close()
            self.assertEqual(forward.call_count, 1)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            torch.testing.assert_close(expected, outputs["mean_actions"], rtol=0, atol=0)
            for key, value in scaler.items():
                torch.testing.assert_close(value, agent._state_preprocessor.state_dict()[key], rtol=0, atol=0)

    def test_exact_source_migration_preserves_legacy_and_rejects_drift(self):
        compatibility = base.bootstrap.offline_module("compatibility")
        current = base.artifacts.code_identity()["files"]
        for old in (compatibility.BEFORE_ALPHA_RECORDING, compatibility.BEFORE_VTP_CONCAT,
                    compatibility.BEFORE_VTT):
            self.assertTrue(compatibility.equivalent_p_optimization(old, current))
        wrong = dict(current); wrong[next(k for k in wrong if k.endswith("fusion.py"))] = "unknown"
        self.assertFalse(compatibility.equivalent_p_optimization(compatibility.BEFORE_ALPHA_RECORDING, wrong))
        wrong_old = dict(compatibility.BEFORE_ALPHA_RECORDING)
        wrong_old[next(k for k in wrong_old if k.endswith("fusion.py"))] = "unknown"
        self.assertFalse(compatibility.equivalent_p_optimization(wrong_old, current))


if __name__ == "__main__":
    unittest.main(verbosity=2)
