"""Record actual decision inputs without extra inference; compare captures on CPU.

Capture is installed by play_paper_positions.py --audit_output DIR. This CLI
compares two captures; neither recorded inputs nor actions are fed back to a sim.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def numpy_copy(value, lane):
    return value[lane].detach().cpu().numpy().copy()


class DecisionAudit:
    """One target episode, including terminal states BEFORE automatic reset.

    Copies selected [N,D] rows to CPU. Hooks observe the existing policy compute
    and reward calls once; no render, sensor data property, scaler or RNG calls
    are introduced. Transfers add synchronization and wall-clock overhead.
    """

    def __init__(self, directory, base, agent, space, *, lane, grid_index, metadata):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.base, self.agent = base, agent
        self.lane, self.grid_index = lane, grid_index
        self.pending, self.frames, self.complete = None, [], False
        self.closed = False
        layout, offset = [], 0
        # skrl flatten_tensorized_space concatenates Dict tensors in sorted key order.
        for key in sorted(space.spaces):
            width = int(np.prod(space.spaces[key].shape))
            layout.append(dict(key=key, start=offset, stop=offset + width))
            offset += width
        self.metadata = dict(metadata, version=1, observation_layout=layout,
                             env_origin=base.scene.env_origins[lane].cpu().tolist(),
                             lane=lane, grid_index=grid_index, complete=False, steps=0,
                             image_source="Existing sensor buffers at decision time; no forced update",
                             scope="Live closed-loop policy; this is a diagnostic capture, not a grid report",
                             positions="env-local world axes, meters; quaternions wxyz",
                             overhead="Selected-row GPU to CPU copies; no additional inference or rendering")
        self._write_metadata()
        self.original_compute = agent.policy.compute
        self.original_rewards = base._get_rewards

        def compute(inputs, role=""):
            if self.pending is not None:
                if "normalized_observation" in self.pending:
                    raise RuntimeError("Expected exactly one policy forward per decision")
                self.pending["normalized_observation"] = numpy_copy(inputs["states"], lane)
            return self.original_compute(inputs, role)

        def rewards():
            result = self.original_rewards()
            if self.pending is not None:
                if "mean_actions" not in self.pending or "normalized_observation" not in self.pending:
                    raise RuntimeError("Missing actual policy output before physics completion")
                row = self.pending
                row.update({key: numpy_copy(value, lane)
                            for key, value in base._trajectory_state("after").items()})
                row.update(processed_actions=numpy_copy(base.processed_actions, lane),
                           success=np.asarray([bool(base.episode.success[lane])]),
                           success_hold=np.asarray([int(base.episode.hold[lane])]),
                           terminated=np.asarray([bool(base.reset_terminated[lane])]),
                           truncated=np.asarray([bool(base.reset_time_outs[lane])]))
                robot = getattr(base, "_robot", None)
                if robot is not None:
                    row["joint_position_targets"] = numpy_copy(robot.data.joint_pos_target, lane)
                self.frames.append(row)
                self.complete = bool(row["terminated"][0] or row["truncated"][0])
                self.pending = None
            return result

        agent.policy.compute = compute
        base._get_rewards = rewards

    def _write_metadata(self):
        (self.directory / "metadata.json").write_text(
            json.dumps(self.metadata, indent=2, allow_nan=False) + "\n")

    def before_decision(self, states):
        if self.pending is not None:
            raise RuntimeError("Previous decision has no post-physics state")
        trial = self.base._trials[self.lane]
        if self.complete or trial is None or trial["grid_index"] != self.grid_index:
            return
        row = dict(raw_observation=numpy_copy(states, self.lane),
                   episode_step=np.asarray([int(self.base.episode_length_buf[self.lane]) + 1]),
                   vector_step=np.asarray([int(self.base.common_step_counter)]))
        row.update({key: numpy_copy(value, self.lane)
                    for key, value in self.base._trajectory_state("before").items()})
        camera = self.base.third_person_camera
        if camera is not None:
            row["visual_rgb"] = numpy_copy(camera._data.output["rgb"], self.lane)
        for name in ("left", "right", "left_down", "right_down"):
            sensor = getattr(self.base, f"gsmini_{name}", None)
            if sensor is not None:
                row[f"tactile_rgb_{name}"] = numpy_copy(sensor._data.output["tactile_rgb"], self.lane)
        if self.base._baseline is not None:
            row["tactile_baseline"] = numpy_copy(self.base._baseline, self.lane)
        self.pending = row

    def after_decision(self, outputs):
        if self.pending is not None:
            self.pending["mean_actions"] = numpy_copy(outputs["mean_actions"], self.lane)
            for key in ("alpha_values", "occlusion_pred_values"):
                if key in outputs:
                    self.pending[key] = numpy_copy(outputs[key], self.lane)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.agent.policy.compute = self.original_compute
        self.base._get_rewards = self.original_rewards
        if self.frames:
            keys = self.frames[0].keys()
            arrays = {key: np.stack([row[key] for row in self.frames]) for key in keys}
            path = self.directory / "audit.npz"
            np.savez_compressed(path, **arrays)
            self.metadata["audit_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.metadata.update(complete=self.complete, steps=len(self.frames),
                             unfinished_decision=self.pending is not None)
        self._write_metadata()


def read_capture(directory):
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text())
    path = directory / "audit.npz"
    if metadata["version"] != 1 or hashlib.sha256(path.read_bytes()).hexdigest() != metadata["audit_sha256"]:
        raise ValueError("Unsupported or tampered capture")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    count = metadata["steps"]
    if count < 1 or any(len(value) != count or not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("Invalid capture array length or values")
    return metadata, arrays


def compare_captures(left, right, *, atol=1e-6):
    if not math.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")
    lm, la = read_capture(left)
    rm, ra = read_capture(right)
    for key in ("task_id", "checkpoint_sha256", "encoder_sha256", "scene_hash", "scaler_sha256",
                "observation_layout", "actor_keys", "control_dt_s", "action_scales", "grid_index"):
        if lm[key] != rm[key]:
            raise ValueError(f"Incompatible captures: {key}")
    count = min(lm["steps"], rm["steps"])
    if not np.array_equal(la["episode_step"][:count], ra["episode_step"][:count]):
        raise ValueError("Episode steps do not align")

    def difference(a, b):
        if a.shape != b.shape:
            raise ValueError("Compared array shapes differ")
        delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
        per_step = delta.reshape(count, -1).max(axis=1)
        ids = np.flatnonzero(per_step > atol)
        return dict(first_difference_step=int(la["episode_step"][ids[0], 0]) if len(ids) else None,
                    max_abs_difference=float(delta.max()), mean_abs_difference=float(delta.mean()))

    fields = {}
    for key in sorted(la.keys() & ra.keys() - {"raw_observation", "normalized_observation", "vector_step"}):
        fields[key] = difference(la[key][:count], ra[key][:count])
    inputs = {}
    for kind in ("raw_observation", "normalized_observation"):
        inputs[kind] = {}
        for field in lm["observation_layout"]:
            key, start, stop = field["key"], field["start"], field["stop"]
            inputs[kind][key] = dict(difference(la[kind][:count, start:stop], ra[kind][:count, start:stop]),
                                     read_by_actor=key in lm["actor_keys"])
    configuration_keys = ("num_envs", "environment_seed", "schedule_seed", "source_schedule",
                          "env_origin", "gui", "rendering_mode", "torch_version", "torch_backend",
                          "diagnostic_overrides")
    configuration = {key: [lm.get(key), rm.get(key)] for key in configuration_keys
                     if lm.get(key) != rm.get(key)}
    def earliest(items):
        steps = [item["first_difference_step"] for item in items
                 if item["first_difference_step"] is not None]
        return min(steps) if steps else None

    first = {kind: earliest(item for item in inputs[kind].values() if item["read_by_actor"])
             for kind in inputs}
    first.update({key: fields[key]["first_difference_step"] for key in ("mean_actions", "processed_actions")})
    if "joint_position_targets" in fields:
        first["joint_position_targets"] = fields["joint_position_targets"]["first_difference_step"]
    for phase in ("before", "after"):
        first[f"physical_state_{phase}"] = earliest(
            value for key, value in fields.items() if key.endswith("_" + phase))
    return dict(left=str(left), right=str(right), compared_steps=count, atol=atol,
                both_episodes_complete=lm["complete"] and rm["complete"],
                configuration_differences=configuration,
                first_differences=first, fields=fields, observations=inputs,
                results={"left": dict(steps=lm["steps"], success=bool(la["success"][-1, 0])),
                         "right": dict(steps=rm["steps"], success=bool(ra["success"][-1, 0]))},
                interpretation="First differences localize observed divergence; they do not alone establish causality. "
                               "A matching binary result does not establish equivalent closed-loop trajectories.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", required=True)
    parser.add_argument("--right", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--atol", type=float, default=1e-6)
    args = parser.parse_args()
    report = compare_captures(args.left, args.right, atol=args.atol)
    with Path(args.output).open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: report[key] for key in
                      ("compared_steps", "both_episodes_complete", "configuration_differences", "first_differences", "results")}, indent=2))
    print(f"[PAPER AUDIT] comparison: {args.output}")


if __name__ == "__main__":
    main()
