"""Streaming, simulator-independent storage of pre/post-reset-safe trajectories."""

import csv
import json
from pathlib import Path

import numpy as np

from .artifacts import file_hash, write_json
from .protocol import ALL_TASKS, episode_steps

SCHEMA_VERSION = 1
STATE_DIMS = {"joint_pos": 9, "joint_vel": 9, "tcp_pos": 3, "tcp_quat": 4,
              "object_pos": 3, "object_quat": 4, "object_lin_vel": 3, "object_ang_vel": 3}
INDEX_FIELDS = ("trial_index", "round_index", "grid_index", "env_id", "x", "y", "steps", "success",
                "terminated", "truncated", "termination_reason", "initial_object_x", "initial_object_y",
                "initial_object_z", "initial_xy_error_m", "file", "sha256")


def tensor_batch_to_numpy(fields):
    """Copy a [N,D] field collection to CPU with one synchronization, no RNG use."""
    import torch
    keys = list(fields)
    values = [fields[key].detach().reshape(fields[key].shape[0], -1).float() for key in keys]
    packed = torch.cat(values, dim=-1).cpu().numpy()
    result, offset = {}, 0
    for key, value in zip(keys, values):
        result[key] = packed[:, offset:offset + value.shape[1]]
        offset += value.shape[1]
    return result


def actor_proprio_inputs(agent, states, space):
    """Raw and actually normalized proprioception; never update scaler statistics."""
    from skrl.utils.spaces.torch import unflatten_tensorized_space
    raw = unflatten_tensorized_space(space, states)["proprio_obs"]
    scaled = agent._state_preprocessor(states.float(), train=False)
    normalized = unflatten_tensorized_space(space, scaled)["proprio_obs"]
    return raw, normalized


def trajectory_horizon(metadata):
    """Infer old artifacts' limits and reject an explicitly conflicting limit."""
    spec = ALL_TASKS.get(metadata.get("task_id"))
    declared = metadata.get("success_definition", {}).get("max_episode_steps")
    limit = episode_steps(spec.reward_version) if spec else (declared if declared is not None else 200)
    if declared is not None and declared != limit:
        raise ValueError("Trajectory horizon does not match the task protocol")
    return limit


class TrajectoryRecorder:
    def __init__(self, output, metadata, schedule, *, control_dt, action_scales):
        self.directory = Path(output) / "trajectories"
        self.directory.mkdir(parents=True, exist_ok=False)
        self.metadata = dict(metadata)
        self.max_episode_steps = trajectory_horizon(metadata)
        self.schedule = {row["trial_index"]: dict(row) for row in schedule}
        if len(self.schedule) != len(schedule):
            raise ValueError("Duplicate trajectory schedule IDs")
        self.control_dt = float(control_dt)
        self.action_scales = np.asarray(action_scales, dtype=np.float32)
        if self.control_dt <= 0 or self.action_scales.shape != (5,) or not np.isfinite(self.action_scales).all() or (self.action_scales <= 0).any():
            raise ValueError("Positive control timestep and five positive action scales are required")
        self.active, self.finished, self.pending = {}, {}, None
        self.frames = 0
        self.complete = False
        self.stream = (self.directory / "index.csv").open("x", newline="")
        self.writer = csv.DictWriter(self.stream, fieldnames=INDEX_FIELDS)
        self.writer.writeheader()
        write_json(self.directory / "schema.json", dict(version=SCHEMA_VERSION,
            positions="environment-local world axes, meters; quaternion wxyz; velocities m/s and rad/s",
            phases="before=Actor decision state; after=post-physics before any automatic reset",
            joints="9 positions (7 arm rad, 2 fingers m); matching velocities rad/s and m/s",
            actions="requested policy-level [dx,dy,dz,dyaw,gripper] before scaling/clipping",
            policy_mean_actions="current checkpoint's deterministic mean, including during sequence replay",
            processed_actions="actual scaled/clipped commands; action_scales converts back to normalized units",
            actor_proprio="raw and normalized 18-D proprioception; other modalities are not stored",
            contact="no contact sensor is added; proximity or object motion must not be called measured contact",
            collision="robot-body-below-ground termination flag; not a generic contact/collision measurement",
            state_dimensions=STATE_DIMS, control_dt_s=self.control_dt, action_scales=self.action_scales.tolist()))
        self._write_manifest()

    def _write_manifest(self):
        self.stream.flush()
        write_json(self.directory / "manifest.json", dict(version=SCHEMA_VERSION, complete=self.complete,
            expected_trials=len(self.schedule), completed_trials=len(self.finished), frames=self.frames,
            index_sha256=file_hash(self.directory / "index.csv"),
            schema_sha256=file_hash(self.directory / "schema.json"), metadata=self.metadata))

    @staticmethod
    def _validate_batch(fields, count):
        for key, value in fields.items():
            if value.ndim != 2 or value.shape[0] != count or not np.isfinite(value).all():
                raise ValueError(f"Invalid trajectory field: {key}")

    def before_step(self, trials, fields):
        if self.pending is not None:
            raise ValueError("Previous trajectory transition has no post-physics frame")
        self._validate_batch(fields, len(trials))
        self.pending = {}
        for env_id, trial in enumerate(trials):
            if trial is None:
                continue  # Exhausted lanes must not create extra trial records.
            trial_id = trial["trial_index"]
            if trial_id not in self.schedule or trial_id in self.finished:
                raise ValueError("Unexpected/repeated trajectory trial")
            if any(trial[k] != self.schedule[trial_id][k] for k in ("grid_index", "round_index", "x", "y")):
                raise ValueError("Trajectory schedule changed")
            entry = self.active.setdefault(trial_id, dict(trial=trial.copy(), env_id=env_id, frames=[]))
            if entry["env_id"] != env_id:
                raise ValueError("Trajectory reassigned to another lane")
            frame = {key: value[env_id].copy() for key, value in fields.items()}
            if int(frame["episode_step"][0]) != len(entry["frames"]) + 1:
                raise ValueError("Trajectory episode steps are not contiguous")
            self.pending[env_id] = (trial_id, frame)

    def after_step(self, fields):
        if self.pending is None:
            raise ValueError("Trajectory post-frame has no matching Actor decision")
        count = next(iter(fields.values())).shape[0]
        self._validate_batch(fields, count)
        for env_id, (trial_id, frame) in self.pending.items():
            frame.update({key: value[env_id].copy() for key, value in fields.items()})
            entry = self.active[trial_id]
            entry["frames"].append(frame)
            self.frames += 1
            if bool(frame["terminated"][0]) or bool(frame["truncated"][0]):
                self._finish_trial(trial_id)
        self.pending = None
        self.stream.flush()

    def _finish_trial(self, trial_id):
        entry = self.active.pop(trial_id)
        trial, frames = entry["trial"], entry["frames"]
        if not 1 <= len(frames) <= self.max_episode_steps:
            raise ValueError("Invalid trajectory episode length")
        if any(set(frame) != set(frames[0]) for frame in frames):
            raise ValueError("Trajectory schema changed during an episode")
        arrays = {key: np.stack([frame[key] for frame in frames]) for key in frames[0]}
        arrays["sim_time_s"] = arrays["episode_step"][:, 0].astype(np.float64) * self.control_dt
        initial = arrays["object_pos_before"][0]
        error = float(np.linalg.norm(initial[:2] - np.array([trial["x"], trial["y"]])))
        if error > 1e-5:
            raise ValueError(f"Trial {trial_id} initial XY differs from reset schedule by {error} m")
        arrays.update(trial_index=np.int64(trial_id), grid_index=np.int64(trial["grid_index"]),
            round_index=np.int64(trial["round_index"]), planned_xy=np.array([trial["x"], trial["y"]]),
            actual_initial_xyz=initial, env_id=np.int64(entry["env_id"]), control_dt_s=np.float64(self.control_dt),
            action_scales=self.action_scales,
            **{key: np.array(str(self.metadata[key])) for key in
               ("task_id", "scene_hash", "checkpoint_sha256", "reward_protocol")})
        filename = f"trial_{trial_id:06d}.npz"
        np.savez_compressed(self.directory / filename, **arrays)
        final = frames[-1]
        success, terminated, truncated = (int(final[key][0]) for key in ("success", "terminated", "truncated"))
        row = dict(trial_index=trial_id, round_index=trial["round_index"], grid_index=trial["grid_index"],
            env_id=entry["env_id"], x=trial["x"], y=trial["y"], steps=len(frames), success=success,
            terminated=terminated, truncated=truncated,
            termination_reason="collision" if final["collision"][0] else "success" if terminated and success else "timeout",
            initial_object_x=float(initial[0]), initial_object_y=float(initial[1]), initial_object_z=float(initial[2]),
            initial_xy_error_m=error, file=filename, sha256=file_hash(self.directory / filename))
        self.writer.writerow(row)
        self.finished[trial_id] = row

    def finalize(self, rows):
        if self.pending is not None or self.active or set(self.finished) != set(self.schedule):
            raise ValueError("Incomplete trajectory recording; cannot mark it complete")
        if len(rows) != len(self.finished) or {row["trial_index"] for row in rows} != set(self.finished):
            raise ValueError("Trajectory/trial count mismatch")
        for row in rows:
            saved = self.finished[row["trial_index"]]
            for key in ("success", "terminated", "truncated", "termination_reason"):
                if row[key] != saved[key]:
                    raise ValueError(f"Trajectory terminal snapshot mismatch: {key}")
            if row["episode_steps"] != saved["steps"]:
                raise ValueError("Trajectory length differs from completed trial")
        self.complete = True
        self._write_manifest()
        return dict(directory="trajectories", complete=True, trials=len(self.finished), frames=self.frames,
                    manifest_sha256=file_hash(self.directory / "manifest.json"))

    def close(self):
        if not self.stream.closed:
            self._write_manifest()
            self.stream.close()


class ReplayActions:
    """Fixed policy-level commands; the normal IK/PD controllers remain active."""

    def __init__(self, path, metadata, *, control_dt, action_scales, padding="zero"):
        self.path = Path(path).resolve()
        if padding not in ("zero", "last"):
            raise ValueError("Unknown sequence padding")
        with np.load(self.path, allow_pickle=False) as data:
            for key in ("task_id", "scene_hash", "checkpoint_sha256", "reward_protocol"):
                if str(data[key].item()) != str(metadata[key]):
                    raise ValueError(f"Replay trajectory contract mismatch: {key}")
            if not np.isclose(float(data["control_dt_s"]), control_dt, rtol=0, atol=1e-9):
                raise ValueError("Replay control timestep mismatch")
            if not np.allclose(data["action_scales"], action_scales, rtol=0, atol=1e-8):
                raise ValueError("Replay action scales mismatch")
            self.actions = data["actions"].copy()
            self.reference_trial = int(data["trial_index"])
        limit = trajectory_horizon(metadata)
        if self.actions.ndim != 2 or self.actions.shape[1] != 5 or not 1 <= len(self.actions) <= limit:
            raise ValueError(f"Replay requires a [1..{limit},5] policy-level action sequence")
        if not np.isfinite(self.actions).all():
            raise ValueError("Replay action sequence is non-finite")
        self.padding = padding

    def at(self, episode_steps):
        indices = np.asarray(episode_steps, dtype=int).reshape(-1)
        if (indices < 0).any():
            raise ValueError("Negative replay episode step")
        result = self.actions[np.minimum(indices, len(self.actions)-1)].copy()
        if self.padding == "zero":
            result[indices >= len(self.actions)] = 0
        return result

    def metadata(self):
        return dict(file=str(self.path), sha256=file_hash(self.path), reference_trial=self.reference_trial,
                    recorded_steps=len(self.actions), padding=self.padding,
                    definition="fixed high-level command sequence; normal feedback IK/PD remains active")
