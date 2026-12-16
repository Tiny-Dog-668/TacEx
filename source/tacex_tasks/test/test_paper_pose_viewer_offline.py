"""CPU checks for trace integrity, terminal poses and render-only playback."""

import ast
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts/diagnostics/view_paper_trajectory.py"
spec = importlib.util.spec_from_file_location("paper_pose_viewer", SCRIPT)
viewer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(viewer)


class PoseViewerChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name)
        self.directory = self.run / "trajectories"
        self.directory.mkdir()
        self.metadata = dict(task_id="test", scene_hash="scene", checkpoint_sha256="checkpoint",
                             reward_protocol="reward", joint_names=[f"joint{i}" for i in range(9)])
        self.arrays = {key: np.array(value) for key, value in self.metadata.items() if key != "joint_names"}
        self.arrays.update(grid_index=np.int64(199), trial_index=np.int64(199), round_index=np.int64(0),
                           control_dt_s=np.float64(1/60), success=np.zeros((2, 1)),
                           terminated=np.zeros((2, 1)), truncated=np.array([[0], [1]]))
        for key, dim in dict(joint_pos=9, joint_vel=9, object_pos=3, object_quat=4,
                             object_lin_vel=3, object_ang_vel=3, tcp_pos=3).items():
            for phase in ("before", "after"):
                self.arrays[f"{key}_{phase}"] = np.zeros((2, dim), np.float32)
        for phase in ("before", "after"):
            self.arrays[f"object_quat_{phase}"][:, 0] = 1
        self.arrays["object_pos_before"][:] = [[.53, .125, .06], [.53, .125, .061]]
        self.arrays["object_pos_after"][:] = [[.53, .125, .061], [.54, .125, .062]]
        self.write()

    def write(self):
        path = self.directory / "trial_000199.npz"
        np.savez_compressed(path, **self.arrays)
        entry = dict(grid_index=199, trial_index=199, round_index=0, steps=2,
                     success=0, terminated=0, truncated=1, termination_reason="timeout",
                     file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        index = self.directory / "index.csv"
        with index.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(entry))
            writer.writeheader()
            writer.writerow(entry)
        schema = self.directory / "schema.json"
        schema.write_text("{}")
        manifest = dict(version=1, complete=True, metadata=self.metadata,
                        index_sha256=hashlib.sha256(index.read_bytes()).hexdigest(),
                        schema_sha256=hashlib.sha256(schema.read_bytes()).hexdigest())
        (self.directory / "manifest.json").write_text(json.dumps(manifest))
        (self.run / "summary.json").write_text(json.dumps(dict(self.metadata, complete=True)))

    def test_frames_preserve_initial_and_terminal_state_without_interpolation(self):
        trace = viewer.load_trace(self.run, 199)
        expected = np.concatenate([self.arrays["object_pos_before"][:1], self.arrays["object_pos_after"]])
        np.testing.assert_array_equal(trace["frames"]["object_pos"], expected)
        np.testing.assert_allclose(trace["frames"]["time_s"], [0, 1/60, 2/60])
        self.assertEqual(trace["entry"]["termination_reason"], "timeout")

    def test_missing_grid_is_rejected(self):
        with self.assertRaises(ValueError):
            viewer.load_trace(self.run, 7)

    def test_modified_npz_is_rejected(self):
        with (self.directory / "trial_000199.npz").open("ab") as f:
            f.write(b"modified")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            viewer.load_trace(self.run, 199)

    def test_foreign_trace_identity_is_rejected(self):
        self.arrays["scene_hash"] = np.array("another scene")
        self.write()
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            viewer.load_trace(self.run, 199)

    def test_nonfinite_pose_and_invalid_quaternion_are_rejected(self):
        self.arrays["joint_pos_after"][0, 0] = np.nan
        self.write()
        with self.assertRaisesRegex(ValueError, "Invalid recorded state"):
            viewer.load_trace(self.run, 199)
        self.arrays["joint_pos_after"][0, 0] = 0
        self.arrays["object_quat_after"][0, 0] = 2
        self.write()
        with self.assertRaisesRegex(ValueError, "normalized wxyz"):
            viewer.load_trace(self.run, 199)

    def test_wrong_terminal_flag_is_rejected(self):
        self.arrays["truncated"][-1, 0] = 0
        self.write()
        with self.assertRaisesRegex(ValueError, "Terminal state mismatch"):
            viewer.load_trace(self.run, 199)

    def test_joints_are_matched_by_name(self):
        self.assertEqual(viewer.joint_order(["arm", "left", "right"], ["right", "arm", "left"]), [2, 0, 1])
        with self.assertRaises(ValueError):
            viewer.joint_order(["arm"], ["other"])

    def test_viewer_has_no_physics_step_or_policy_inference(self):
        tree = ast.parse(SCRIPT.read_text())
        attributes = [node.func.attr for node in ast.walk(tree)
                      if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)]
        self.assertNotIn("step", attributes)
        self.assertNotIn("act", attributes)
        self.assertIn("render", attributes)
        self.assertIn("forward", attributes)


if __name__ == "__main__":
    unittest.main()
