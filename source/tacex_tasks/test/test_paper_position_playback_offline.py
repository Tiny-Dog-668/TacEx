"""Small CPU checks for selected-position playback; no Isaac imports."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "paper_position_playback", REPO / "scripts/diagnostics/play_paper_positions.py")
playback = importlib.util.module_from_spec(spec)
spec.loader.exec_module(playback)


class PositionPlaybackChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "cases.json"
        self.data = dict(task_id="TacEx-Paper-VTPConcat-Downsample32-Drawer-Occlusion-Cuboid-v3",
                         cases=[dict(grid_index=i, x=.515, y=y, reset_seed=42+i,
                                     failures=5, repeats=5) for i, y in [(7, -.085), (8, -.08)]])
        self.write()

    def write(self):
        self.path.write_text(json.dumps(self.data))

    def test_filter_preserves_requested_order_and_rejects_unknown_or_duplicate_ids(self):
        _, rows = playback.read_cases(self.path, [8, 7])
        self.assertEqual([r["grid_index"] for r in rows], [8, 7])
        for ids in ([199], [7, 7]):
            with self.assertRaises(ValueError):
                playback.read_cases(self.path, ids)

    def test_wrong_position_is_rejected(self):
        self.data["cases"][0]["y"] = -.08
        self.write()
        with self.assertRaises(ValueError):
            playback.read_cases(self.path)

    def test_incomplete_failure_and_duplicate_cases_are_rejected(self):
        self.data["cases"][0]["failures"] = 4
        self.write()
        with self.assertRaises(ValueError):
            playback.read_cases(self.path)
        self.data["cases"] = [self.data["cases"][1]] * 2
        self.write()
        with self.assertRaises(ValueError):
            playback.read_cases(self.path)

    def test_async_resets_do_not_advance_other_lane(self):
        lanes = playback.CyclingCases(self.data["cases"], 2)
        self.assertEqual(lanes.next(0)["grid_index"], 7)
        self.assertEqual(lanes.next(0)["grid_index"], 7)
        self.assertEqual(lanes.next(1)["grid_index"], 8)
        self.assertEqual(lanes.next(0)["trial_index"], 4)
        self.assertEqual(lanes.next(1)["trial_index"], 3)

    def test_sequential_repeats_and_source_rows_unchanged(self):
        original = json.dumps(self.data, sort_keys=True)
        lanes = playback.CyclingCases(self.data["cases"], 1, repeat_each=2)
        rows = [lanes.next(0) for _ in range(6)]
        self.assertEqual([r["grid_index"] for r in rows], [7, 7, 8, 8, 7, 7])
        self.assertEqual([r["trial_index"] for r in rows], list(range(6)))
        self.assertEqual(json.dumps(self.data, sort_keys=True), original)

    def test_checkpoint_hash_rejects_other_weights(self):
        checkpoint = Path(self.temp.name) / "weights.pt"
        checkpoint.write_bytes(b"weights")
        self.data["checkpoint_sha256"] = playback.hashlib.sha256(b"weights").hexdigest()
        self.assertEqual(playback.checked_checkpoint(self.data, str(checkpoint)), checkpoint)
        checkpoint.write_bytes(b"other weights")
        with self.assertRaises(ValueError):
            playback.checked_checkpoint(self.data, str(checkpoint))

    def source_fixture(self):
        data = dict(self.data, checkpoint_sha256="weights", scene_hash="scene", seed=42,
                    num_envs=128, source_num_envs=128, rounds=1)
        schedule = playback._bootstrap.offline_module("protocol").schedule_for_version(1, 42, 4)
        row = dict(schedule[199], source_env_id=71)
        run = Path(self.temp.name) / "source"
        run.mkdir()
        summary = {key: data[key] for key in
                   ("task_id", "checkpoint_sha256", "scene_hash", "seed", "num_envs", "rounds")}
        summary["complete"] = True
        source = dict(run=str(run))
        for name, document in [("summary.json", summary), ("schedule.json", schedule)]:
            content = json.dumps(document).encode()
            (run / name).write_bytes(content)
            source[f"{name}_sha256"] = playback.hashlib.sha256(content).hexdigest()
        data["sources"] = [source]
        return data, row, schedule, run

    def test_source_keeps_full_schedule_lane_and_predecessor(self):
        data, row, expected, _ = self.source_fixture()
        schedule, lane = playback.load_source_schedule(data, [row], 128)
        self.assertEqual(schedule, expected)
        self.assertEqual(len(schedule), 1300)
        self.assertEqual(lane, 71)
        queues = playback._bootstrap.offline_module("protocol").TrialLanes(schedule, 128)
        self.assertEqual(queues.next(lane)["grid_index"], 71)
        self.assertEqual(queues.next(lane)["grid_index"], 199)
        self.assertEqual(queues.next(0)["grid_index"], 0)

    def test_source_rejects_lane_count_multiple_targets_and_wrong_assignment(self):
        data, row, _, _ = self.source_fixture()
        for cases, count in [([row], 1), ([row, row], 128), ([dict(row, source_env_id=0)], 128)]:
            with self.assertRaises(ValueError):
                playback.load_source_schedule(data, cases, count)

    def test_source_detects_tampered_schedule(self):
        data, row, _, run = self.source_fixture()
        (run / "schedule.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            playback.load_source_schedule(data, [row], 128)

    def test_source_rejects_filtered_queue_even_if_hash_is_updated(self):
        data, row, schedule, run = self.source_fixture()
        content = json.dumps([schedule[199]]).encode()
        (run / "schedule.json").write_bytes(content)
        data["sources"][0]["schedule.json_sha256"] = playback.hashlib.sha256(content).hexdigest()
        with self.assertRaisesRegex(ValueError, "original task schedule"):
            playback.load_source_schedule(data, [row], 128)

    def test_live_pause_does_not_authorize_steps(self):
        gate = playback.LiveStepGate(paused=True)
        self.assertFalse(gate.take_step(0))
        self.assertFalse(gate.take_step(100))

    def test_live_single_step_runs_once_then_stays_paused(self):
        gate = playback.LiveStepGate()
        gate.single_step()
        self.assertTrue(gate.paused)
        self.assertTrue(gate.take_step(0))
        self.assertFalse(gate.take_step(1))
        gate.single_step()
        gate.single_step()
        self.assertTrue(gate.take_step(2))
        self.assertTrue(gate.take_step(2))
        self.assertFalse(gate.take_step(2))

    def test_live_delay_limits_steps_without_changing_simulation_timestep(self):
        gate = playback.LiveStepGate()
        self.assertTrue(gate.take_step(0))
        gate.after_step(1, .1)
        self.assertFalse(gate.take_step(1.05))
        self.assertTrue(gate.take_step(1.1))

    def test_live_resume_drops_pending_steps_and_releases_delay(self):
        gate = playback.LiveStepGate(paused=True)
        gate.single_step()
        gate.after_step(10, 1)
        gate.toggle()
        self.assertFalse(gate.paused)
        self.assertEqual(gate.pending, 0)
        self.assertTrue(gate.take_step(0))


if __name__ == "__main__":
    unittest.main()
