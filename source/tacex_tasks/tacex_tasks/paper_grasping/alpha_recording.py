"""Read-only, per-decision gate diagnostics; no policy re-evaluation."""

import csv
from pathlib import Path

import numpy as np

from .artifacts import file_hash, write_json
from .trajectory import tensor_batch_to_numpy, trajectory_horizon


def decision_diagnostics(outputs, episode_steps, object_height):
    """Snapshot the SAME Actor call that supplied the executed mean action.

    Values are [N,1], contact ratios [N,4]; episode_steps counts completed
    controls BEFORE this decision. No scaler update, RNG or forward call.
    """
    required = ("alpha_values", "occlusion_pred_values", "alpha_tactile_contact_values")
    missing = [key for key in required if key not in outputs]
    if missing:
        raise ValueError(f"Actor has no VTP gate diagnostics: {missing}")
    return tensor_batch_to_numpy(dict(
        alpha=outputs["alpha_values"], occlusion_prediction=outputs["occlusion_pred_values"],
        contact_ratio=outputs["alpha_tactile_contact_values"],
        episode_step=episode_steps.reshape(-1, 1) + 1,
        object_height_before_m=object_height.reshape(-1, 1)))


class AlphaRecorder:
    """Stream decisions and join terminal snapshots by trial ID, not lane ID."""

    STEP_FIELDS = ("trial_index", "round_index", "grid_index", "env_id", "x", "y", "episode_step",
                   "time_before_s", "alpha", "cross_weight", "occlusion_prediction",
                   "contact_left", "contact_right", "contact_left_down", "contact_right_down",
                   "object_height_before_m")
    DIMENSIONS = dict(alpha=1, occlusion_prediction=1, contact_ratio=4,
                      episode_step=1, object_height_before_m=1)

    def __init__(self, output, metadata, schedule, *, control_dt):
        self.output = Path(output)
        self.metadata = dict(metadata)
        self.schedule = {row["trial_index"]: dict(row) for row in schedule}
        if not self.schedule or len(self.schedule) != len(schedule):
            raise ValueError("Alpha recording needs a nonempty, unique trial schedule")
        self.control_dt = float(control_dt)
        if not np.isfinite(self.control_dt) or self.control_dt <= 0:
            raise ValueError("Invalid alpha recording control timestep")
        self.horizon = trajectory_horizon(metadata)
        self.values = {}
        self.frames = 0
        self.stream = (self.output / "alpha_steps.csv").open("x", newline="")
        self.writer = csv.DictWriter(self.stream, fieldnames=self.STEP_FIELDS)
        self.writer.writeheader()
        from .methods import get_method
        variant = self.metadata.get("spec", {}).get("policy_variant", "default")
        method = get_method(variant)
        semantics = getattr(method, "ALPHA_SCHEMA", {}) if method is not None else {}
        schema = dict(version=1,
            phase="Actor decision before physics; first decision time is 0 seconds",
            alpha="coefficient of tactile-only branch; cross_weight=1-alpha",
            equation="z=alpha*tactile+(1-alpha)*tactile_cross",
            source="per-environment outputs from the same agent.act call as policy_mean_actions",
            contact="RGB-derived GelSight area ratios in left/right/left_down/right_down order; not target-specific",
            occlusion="Actor prediction, not measured dynamic occlusion or the XY auxiliary label",
            height="object center height in environment-local world axes, meters",
            metadata=self.metadata)
        # Preserve the original schema/CSV behavior for existing VTP. New gates
        # explicitly describe their distinct coefficients and depth measurements.
        schema.update(semantics)
        write_json(self.output / "alpha_schema.json", schema)

    def record(self, trials, fields):
        n = len(trials)
        if set(fields) != set(self.DIMENSIONS):
            raise ValueError("Missing or unexpected alpha diagnostic fields")
        for key, dim in self.DIMENSIONS.items():
            value = fields[key]
            if value.shape != (n, dim) or not np.isfinite(value).all():
                raise ValueError(f"Invalid alpha diagnostic: {key}")
            if key in ("alpha", "occlusion_prediction", "contact_ratio") and ((value < 0).any() or (value > 1).any()):
                raise ValueError(f"Alpha diagnostic outside [0,1]: {key}")
        for env_id, trial in enumerate(trials):
            if trial is None:
                continue
            trial_id = trial["trial_index"]
            if trial_id not in self.schedule or trial != self.schedule[trial_id]:
                raise ValueError("Alpha trial schedule changed")
            step = float(fields["episode_step"][env_id, 0])
            values = self.values.setdefault(trial_id, [])
            if step != len(values) + 1 or step > self.horizon:
                raise ValueError("Alpha episode steps repeated, skipped or beyond the horizon")
            alpha = float(fields["alpha"][env_id, 0])
            row = {key: trial[key] for key in ("trial_index", "round_index", "grid_index", "x", "y")}
            row.update(env_id=env_id, episode_step=int(step), time_before_s=(step-1)*self.control_dt,
                alpha=alpha, cross_weight=1-alpha,
                occlusion_prediction=float(fields["occlusion_prediction"][env_id, 0]),
                object_height_before_m=float(fields["object_height_before_m"][env_id, 0]))
            row.update(dict(zip(self.STEP_FIELDS[11:15], fields["contact_ratio"][env_id].tolist())))
            self.writer.writerow(row)
            values.append(alpha)
            self.frames += 1
        self.stream.flush()

    def finalize(self, rows):
        ids = [row["trial_index"] for row in rows]
        if len(ids) != len(set(ids)) or set(ids) != set(self.schedule) or set(self.values) != set(ids):
            raise ValueError("Incomplete or duplicated alpha trials")
        enriched = []
        for row in rows:
            values = np.asarray(self.values[row["trial_index"]], dtype=np.float64)
            if len(values) != row["episode_steps"]:
                raise ValueError("Alpha decision count differs from terminal episode length")
            enriched.append({**row, "alpha_mean": float(values.mean()), "alpha_min": float(values.min()),
                "alpha_max": float(values.max()), "alpha_std": float(values.std()),
                "alpha_first": float(values[0]), "alpha_last": float(values[-1]),
                "alpha_ge_0_9_fraction": float((values >= .9).mean()),
                "alpha_le_0_1_fraction": float((values <= .1).mean())})
        with (self.output / "alpha_trials.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(enriched[0]))
            writer.writeheader()
            writer.writerows(sorted(enriched, key=lambda row: row["trial_index"]))
        all_values = np.concatenate([np.asarray(v) for v in self.values.values()])
        report = dict(complete=True, trials=len(rows), frames=self.frames,
            alpha_frame_weighted_mean=float(all_values.mean()),
            alpha_min=float(all_values.min()), alpha_max=float(all_values.max()),
            alpha_ge_0_9_fraction=float((all_values >= .9).mean()),
            alpha_le_0_1_fraction=float((all_values <= .1).mean()),
            alpha_trial_weighted_mean=float(np.mean([row["alpha_mean"] for row in enriched])),
            by_outcome={str(success): dict(trials=len(group),
                mean_trial_alpha=float(np.mean([r["alpha_mean"] for r in group])) if group else None)
                for success in (0, 1)
                for group in ([r for r in enriched if int(r["success"]) == success],)},
            metadata=self.metadata,
            files={name: file_hash(self.output / name) for name in
                   ("alpha_steps.csv", "alpha_trials.csv", "alpha_schema.json")})
        write_json(self.output / "alpha_summary.json", report)
        return {key: report[key] for key in ("complete", "trials", "frames", "alpha_frame_weighted_mean")}

    def close(self):
        self.stream.close()
