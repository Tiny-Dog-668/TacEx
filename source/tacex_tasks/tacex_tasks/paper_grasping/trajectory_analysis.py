"""Offline evidence for repeated trajectories; descriptive results, not causal claims."""

import csv
import json
from pathlib import Path

import numpy as np

from .artifacts import file_hash, json_hash, write_json, code_identity
from .evaluation import write_csv
from .trajectory import STATE_DIMS, SCHEMA_VERSION, trajectory_horizon


def inspect_nominal_reset(checkpoint):
    """Inspect a trained P actor on a constructed reset pose, without Isaac."""
    import torch
    import gymnasium as gym
    from skrl.utils.spaces.torch import flatten_tensorized_space
    from .artifacts import load_run
    from .models import StateBaselineActor, PaperStateScaler
    checkpoint = Path(checkpoint).expanduser().resolve()
    manifest_path = checkpoint.parent.parent / "params/manifest.json"
    original = json.loads(manifest_path.read_text())
    run, manifest = load_run(checkpoint, original["task_id"])
    if manifest["spec"]["modality"] != "P" or manifest["version"] < 2:
        raise ValueError("Nominal reset inspection requires a compact P task (v1 or later)")
    cfg = json.loads((run / "params/env.json").read_text())
    space = gym.spaces.Dict({key: gym.spaces.Box(-np.inf, np.inf, (dim,), np.float32)
                             for key, dim in cfg["observation_space"].items()})
    actor = StateBaselineActor(space, gym.spaces.Box(-1, 1, (5,), np.float32), "cpu", modality="P")
    scaler = PaperStateScaler(space, device="cpu")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    actor.load_state_dict(payload["policy"])
    scaler.load_state_dict(payload["state_preprocessor"])
    actor.eval()
    positions = cfg["robot"]["init_state"]["joint_pos"]
    q = [positions[f"panda_joint{i}"] for i in range(1, 8)] + [positions["panda_finger_joint.*"]]*2
    obs = {key: torch.zeros(1, dim) for key, dim in cfg["observation_space"].items()}
    obs["proprio_obs"] = torch.tensor([q+[0.]*9], dtype=torch.float32)
    with torch.inference_mode():
        normalized = scaler(flatten_tensorized_space(obs), train=False)
        mean = actor.compute({"states": normalized})[0][0].numpy()
    scales = np.array([cfg["action_scale"]]*4+[cfg["gripper_action_scale"]])
    return dict(definition="Constructed nominal reset pose, NOT an observed simulator frame",
        joint_order_assumption=[f"panda_joint{i}" for i in range(1, 8)]+["panda_finger_joint1", "panda_finger_joint2"],
        task_id=manifest["task_id"], checkpoint=str(checkpoint), checkpoint_sha256=file_hash(checkpoint),
        training_manifest_sha256=file_hash(run / "params/manifest.json"), analysis_code=code_identity(),
        nominal_proprio=obs["proprio_obs"][0].tolist(), raw_mean_actions=mean.tolist(),
        normalized_commands=np.clip(mean, -1, 1).tolist(), processed_commands=(np.clip(mean, -1, 1)*scales).tolist(),
        saturated_channels=(np.abs(mean) >= 1.).tolist(),
        limitation="Confirms clipping at a hypothetical nominal pose only; real per-frame recordings are required.")


def load_recording(run):
    run = Path(run).resolve()
    directory = run / "trajectories"
    if not (directory / "manifest.json").is_file():
        raise ValueError("This run has no per-step trajectories. Rerun evaluate_800.py --record_trajectories; "
                         "old trial summaries cannot reconstruct trajectories.")
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("version") != SCHEMA_VERSION or not manifest.get("complete"):
        raise ValueError("A complete, supported trajectory recording is required")
    summary = json.loads((run / "summary.json").read_text())
    if not summary.get("complete"):
        raise ValueError("Evaluation is incomplete; do not analyze it as a completed experiment")
    for name in ("index", "schema"):
        suffix = "csv" if name == "index" else "json"
        if file_hash(directory / f"{name}.{suffix}") != manifest[f"{name}_sha256"]:
            raise ValueError(f"Trajectory {name} hash mismatch")
    with (directory / "index.csv").open() as stream:
        index = list(csv.DictReader(stream))
    with (run / "trials.csv").open() as stream:
        trials = list(csv.DictReader(stream))
    scheduled = json.loads((run / "schedule.json").read_text())
    if json_hash(scheduled) != manifest["metadata"]["schedule_sha256"]:
        raise ValueError("Recorded trajectory schedule hash mismatch")
    trial_map = {int(row["trial_index"]): row for row in trials}
    plan = {int(row["trial_index"]): row for row in scheduled}
    if (len(index) != manifest["expected_trials"] or len(index) != len(plan)
            or len(index) != manifest["completed_trials"] or len(trial_map) != len(trials)
            or len(plan) != len(scheduled)):
        raise ValueError("Trajectory schedule/trial counts are incomplete or duplicated")
    records, seen = [], set()
    schema = json.loads((directory / "schema.json").read_text())
    required = {f"{key}_{phase}": dim for key, dim in STATE_DIMS.items() for phase in ("before", "after")}
    required.update(actions=5, policy_mean_actions=5, processed_actions=5,
        actor_proprio_raw=18, actor_proprio_normalized=18, episode_step=1, reward=1,
        success_hold=1, success=1, terminated=1, truncated=1, collision=1)
    for row in index:
        trial_id = int(row["trial_index"])
        if trial_id in seen or trial_id not in plan or trial_id not in trial_map:
            raise ValueError("Unexpected/duplicate trajectory ID")
        seen.add(trial_id)
        filename = directory / row["file"]
        if filename.resolve().parent != directory.resolve() or file_hash(filename) != row["sha256"]:
            raise ValueError("Trajectory path/hash mismatch")
        with np.load(filename, allow_pickle=False) as data:
            arrays = {key: data[key].copy() for key in data.files}
        count = int(row["steps"])
        if not 1 <= count <= trajectory_horizon(manifest["metadata"]):
            raise ValueError("Invalid recorded episode length")
        for key, dim in required.items():
            if key not in arrays or arrays[key].shape != (count, dim) or not np.isfinite(arrays[key]).all():
                raise ValueError(f"Missing/invalid trajectory field {key}: trial {trial_id}")
        if not np.array_equal(arrays["episode_step"][:, 0], np.arange(1, count+1)):
            raise ValueError("Trajectory contains missing/repeated control steps")
        if int(arrays["trial_index"]) != trial_id:
            raise ValueError("NPZ/index trial mismatch")
        if (not np.isclose(float(arrays["control_dt_s"]), schema["control_dt_s"], rtol=0, atol=1e-9)
                or not np.allclose(arrays["action_scales"], schema["action_scales"], rtol=0, atol=1e-8)):
            raise ValueError("Trajectory control units differ from recording schema")
        for key in ("task_id", "scene_hash", "checkpoint_sha256", "reward_protocol"):
            if str(arrays[key].item()) != str(manifest["metadata"][key]):
                raise ValueError(f"Trajectory provenance mismatch: {key}")
        trial, expected = trial_map[trial_id], plan[trial_id]
        if any(int(row[key]) != expected[key] for key in ("grid_index", "round_index")):
            raise ValueError("Trajectory grid/round mismatch")
        if any(abs(float(row[key])-expected[key]) > 1e-6 for key in ("x", "y")):
            raise ValueError("Trajectory planned XY mismatch")
        if not np.allclose(arrays["object_pos_before"][0, :2], [expected["x"], expected["y"]], rtol=0, atol=1e-5):
            raise ValueError("Actual initial object position differs from schedule")
        if int(trial["episode_steps"]) != count:
            raise ValueError("Recorded length differs from completed episode")
        for key in ("success", "terminated", "truncated"):
            if int(arrays[key][-1, 0]) != int(trial[key]) or int(row[key]) != int(trial[key]):
                raise ValueError(f"Recorded final frame mismatch: {key}")
        if row["termination_reason"] != trial["termination_reason"]:
            raise ValueError("Trajectory/trial termination reason mismatch")
        if np.any(arrays["terminated"][:-1]) or np.any(arrays["truncated"][:-1]):
            raise ValueError("Trajectory continued after a terminal frame")
        if not (arrays["terminated"][-1, 0] or arrays["truncated"][-1, 0]):
            raise ValueError("Trajectory has no final terminal flag")
        if abs(float(arrays["object_pos_after"][:, 2].max())-float(trial["max_height"])) > 1e-5:
            raise ValueError("Recorded height differs from pre-reset terminal snapshot")
        records.append(dict(index=row, arrays=arrays, trial=trial))
    if seen != set(plan) or seen != set(trial_map):
        raise ValueError("Trajectory set does not cover every scheduled trial")
    if sum(len(r["arrays"]["actions"]) for r in records) != manifest["frames"]:
        raise ValueError("Trajectory frame count mismatch")
    records.sort(key=lambda row: int(row["index"]["trial_index"]))
    return manifest, records


def spread(values):
    """RMS per coordinate around the current cohort mean, not pairwise max distance."""
    return float(np.sqrt(np.mean((values-values.mean(axis=0))**2)))


def compare_runs(current, reference):
    def read(run):
        run = Path(run)
        meta = json.loads((run / "metadata.json").read_text())
        summary = json.loads((run / "summary.json").read_text())
        if not summary.get("complete"):
            raise ValueError("Paired comparison requires two complete evaluations")
        with (run / "trials.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        lookup = {int(row["trial_index"]): row for row in rows}
        if len(lookup) != len(rows):
            raise ValueError("Duplicate paired trial IDs")
        return meta, lookup
    meta, rows = read(current)
    other_meta, other = read(reference)
    for key in ("task_id", "scene_hash", "checkpoint_sha256", "reward_protocol", "schedule_sha256",
                "seed", "num_envs", "success_definition"):
        if meta.get(key) != other_meta.get(key):
            raise ValueError(f"Paired comparison contract differs: {key}")
    if rows.keys() != other.keys():
        raise ValueError("Paired comparison is missing trials")
    counts = {"both_success": 0, "only_current_success": 0, "only_reference_success": 0, "both_fail": 0}
    for trial_id, row in rows.items():
        ref = other[trial_id]
        if any(row[key] != ref[key] for key in ("grid_index", "round_index", "reset_seed", "x", "y")):
            raise ValueError("Paired comparison position/schedule mismatch")
        a, b = bool(int(row["success"])), bool(int(ref["success"]))
        key = "both_success" if a and b else "only_current_success" if a else "only_reference_success" if b else "both_fail"
        counts[key] += 1
    return dict(reference=str(Path(reference).resolve()), current_action_source=meta.get("action_source", "policy"),
        reference_action_source=other_meta.get("action_source", "policy"), trials=len(rows), **counts,
        success_rate_difference=(counts["only_current_success"]-counts["only_reference_success"])/len(rows),
        limitation="One reference sequence is a diagnostic baseline, not the best achievable open-loop policy.")


def policy_sensitivity(metadata, records):
    """CPU counterfactual at observed states; not a simulated success-rate ablation."""
    import torch
    import gymnasium as gym
    from .models import StateBaselineActor
    if metadata["spec"]["modality"] != "P":
        raise ValueError("Finger-only sensitivity currently supports P actors only")
    checkpoint = Path(metadata["checkpoint"])
    if file_hash(checkpoint) != metadata["checkpoint_sha256"]:
        raise ValueError("Sensitivity checkpoint hash mismatch")
    space = gym.spaces.Dict({"proprio_obs": gym.spaces.Box(-np.inf, np.inf, (18,), np.float32)})
    actor = StateBaselineActor(space, gym.spaces.Box(-1, 1, (5,), np.float32), "cpu", modality="P")
    actor.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["policy"])
    actor.eval()
    originals = np.concatenate([r["arrays"]["actor_proprio_normalized"] for r in records])
    counterfactuals = originals.copy()
    finger_positions = metadata.get("finger_joint_indices", [7, 8])
    if len(finger_positions) != 2 or len(set(finger_positions)) != 2 or not all(0 <= i < 9 for i in finger_positions):
        raise ValueError("Invalid finger joint indices")
    finger = finger_positions + [i+9 for i in finger_positions]
    offset = np.cumsum([0]+[len(r["arrays"]["actions"]) for r in records])
    for step in range(max(len(r["arrays"]["actions"]) for r in records)):
        indices = [offset[i]+step for i, r in enumerate(records) if len(r["arrays"]["actions"]) > step]
        counterfactuals[np.ix_(indices, finger)] = originals[np.ix_(indices, finger)].mean(axis=0)
    predicted, changed = [], []
    with torch.inference_mode():
        for begin in range(0, len(originals), 4096):
            predicted.append(actor.compute({"states": {"proprio_obs": torch.from_numpy(originals[begin:begin+4096])}})[0].numpy())
            changed.append(actor.compute({"states": {"proprio_obs": torch.from_numpy(counterfactuals[begin:begin+4096])}})[0].numpy())
    predicted, changed = np.concatenate(predicted), np.concatenate(changed)
    recorded = np.concatenate([r["arrays"]["policy_mean_actions"] for r in records])
    error = float(np.max(np.abs(predicted-recorded)))
    if error > 1e-3:
        raise ValueError(f"CPU Actor cannot reproduce recorded means (max error {error}); refuse sensitivity inference")
    difference = changed-predicted
    return dict(definition="Replace only finger proprioception with same-control-step cohort mean; arm channels unchanged",
        cpu_reproduction_max_abs_error=error, raw_action_rms_change=float(np.sqrt(np.mean(difference**2))),
        normalized_executed_command_rms_change=float(np.sqrt(np.mean((np.clip(changed, -1, 1)-np.clip(predicted, -1, 1))**2))),
        raw_action_rms_change_by_channel=np.sqrt(np.mean(difference**2, axis=0)).tolist(),
        limitation="Offline sensitivity at observed states. This does not measure a closed-loop success-rate change.")


def analyze_recording(run, output, *, action_tolerance=1e-4, motion_threshold=.001, near_distance=.06,
                      sensitivity=False, compare_run=None, plots=True):
    if action_tolerance <= 0 or motion_threshold <= 0 or near_distance <= 0:
        raise ValueError("Diagnostic thresholds must be positive")
    run, output = Path(run).resolve(), Path(output).resolve()
    manifest, records = load_recording(run)
    if len(records) < 2:
        raise ValueError("Trajectory similarity requires at least two completed trials")
    metadata = manifest["metadata"]
    lengths = [len(r["arrays"]["actions"]) for r in records]
    shared_prefix = min(lengths)
    scales = records[0]["arrays"]["action_scales"]
    finger_indices = metadata.get("finger_joint_indices", [7, 8])
    arm_indices = [i for i in range(9) if i not in finger_indices]
    timewise, means = [], []
    for step in range(max(lengths)):
        cohort = [r["arrays"] for r in records if len(r["arrays"]["actions"]) > step]
        actions = np.stack([r["actions"][step] for r in cohort])
        commands = np.stack([r["processed_actions"][step]/scales for r in cohort])
        means.append(actions.mean(axis=0))
        row = dict(episode_step=step+1, time_s=(step+1)*float(records[0]["arrays"]["control_dt_s"]), n_active=len(cohort))
        for key, values in dict(requested_action=np.stack([r["actions"][step] for r in cohort]),
            executed_command=commands, normalized_proprio=np.stack([r["actor_proprio_normalized"][step] for r in cohort]),
            tcp_m=np.stack([r["tcp_pos_after"][step] for r in cohort]),
            arm_joint_rad=np.stack([r["joint_pos_after"][step, arm_indices] for r in cohort]),
            finger_joint_m=np.stack([r["joint_pos_after"][step, finger_indices] for r in cohort])).items():
            row[f"{key}_rms_spread"] = spread(values) if len(cohort) > 1 else None
        row["requested_action_max_span"] = float(np.ptp(actions, axis=0).max())
        row["executed_command_max_span"] = float(np.ptp(commands, axis=0).max())
        for index, name in enumerate(("dx", "dy", "dz", "dyaw", "gripper")):
            row[f"{name}_saturation_fraction"] = float(np.mean(np.abs(actions[:, index]) >= 1.))
        timewise.append(row)
    def same_prefix(key):
        return next((i for i, r in enumerate(timewise[:shared_prefix]) if r[key] > action_tolerance), shared_prefix)
    diagnostics = []
    for r in records:
        data, trial = r["arrays"], r["trial"]
        xy_motion = np.linalg.norm(data["object_pos_after"][:, :2]-data["object_pos_before"][0, :2], axis=-1)
        distance = np.linalg.norm(data["tcp_pos_after"]-data["object_pos_after"], axis=-1)
        def first(mask):
            indices = np.flatnonzero(mask)
            return int(indices[0]+1) if len(indices) else None
        diagnostics.append(dict(trial_index=int(r["index"]["trial_index"]), grid_index=int(trial["grid_index"]),
            x=float(trial["x"]), y=float(trial["y"]), success=int(trial["success"]), steps=len(data["actions"]),
            first_lateral_object_motion_step=first(xy_motion > motion_threshold),
            first_tcp_near_object_step=first(distance <= near_distance),
            min_tcp_object_distance_m=float(distance.min()), max_height_m=float(data["object_pos_after"][:, 2].max()),
            terminal_tcp_object_distance_m=float(distance[-1]), max_success_hold_steps=int(data["success_hold"].max()),
            max_object_speed_m_s=float(np.linalg.norm(data["object_lin_vel_after"], axis=-1).max()),
            terminal_object_speed_m_s=float(np.linalg.norm(data["object_lin_vel_after"][-1])),
            terminal_object_vertical_velocity_m_s=float(data["object_lin_vel_after"][-1, 2]),
            max_object_angular_speed_rad_s=float(np.linalg.norm(data["object_ang_vel_after"], axis=-1).max()),
            terminal_finger_joint_position_sum_m=float(data["joint_pos_after"][-1, finger_indices].sum()),
            prefix_action_deviation_rms=float(np.sqrt(np.mean((data["actions"][:shared_prefix]-np.asarray(means[:shared_prefix]))**2))),
            saturation_fraction=float(np.mean(np.abs(data["actions"]) >= 1.)),
            initial_xy_error_m=float(r["index"]["initial_xy_error_m"])))
    initial = np.stack([r["arrays"]["actor_proprio_raw"][0] for r in records])
    all_actions = np.concatenate([r["arrays"]["actions"] for r in records])
    report = dict(version=1, run=str(run), analysis_code=code_identity(),
        trajectory_manifest_sha256=file_hash(run / "trajectories/manifest.json"),
        task_id=metadata["task_id"], checkpoint_sha256=metadata["checkpoint_sha256"],
        action_source=metadata.get("action_source", "policy"), trials=len(records), frames=sum(lengths),
        successes=sum(row["success"] for row in diagnostics), shared_prefix_steps=shared_prefix,
        action_tolerance=action_tolerance, motion_threshold_m=motion_threshold, near_distance_m=near_distance,
        identical_requested_action_prefix_steps=same_prefix("requested_action_max_span"),
        identical_executed_command_prefix_steps=same_prefix("executed_command_max_span"),
        initial_proprio_max_span_by_channel=np.ptp(initial, axis=0).tolist(),
        initial_proprio_max_span=float(np.ptp(initial, axis=0).max()),
        mean_requested_action_rms_spread_shared_prefix=float(np.mean([r["requested_action_rms_spread"] or 0 for r in timewise[:shared_prefix]])),
        mean_executed_command_rms_spread_shared_prefix=float(np.mean([r["executed_command_rms_spread"] or 0 for r in timewise[:shared_prefix]])),
        saturation_fraction_by_channel_frame_weighted=np.mean(np.abs(all_actions) >= 1., axis=0).tolist(),
        all_channels_saturated_fraction_frame_weighted=float(np.mean(np.all(np.abs(all_actions) >= 1., axis=1))),
        saturation_fraction_trial_weighted=float(np.mean([r["saturation_fraction"] for r in diagnostics])),
        replay=metadata.get("replay"),
        limitations=["Similarity does not prove absence of feedback; small state changes can affect decisions.",
            "Late time steps contain survivors only. Use shared_prefix_steps for the fixed-cohort comparison.",
            "Lateral object motion and TCP proximity are interaction proxies, not measured contact.",
            "Height success is not evidence of long-term secure grasping.",
            "One checkpoint and one training seed do not establish cross-seed robustness."])
    if sensitivity:
        report["finger_sensitivity"] = policy_sensitivity(metadata, records)
    if compare_run:
        report["paired_comparison"] = compare_runs(run, compare_run)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "timewise.csv", timewise)
    write_csv(output / "per_trial_diagnostics.csv", diagnostics)
    position = []
    for axis in ("x", "y"):
        for value in sorted({r[axis] for r in diagnostics}):
            selected = [r for r in diagnostics if r[axis] == value]
            k = sum(r["success"] for r in selected)
            position.append(dict(axis=axis, position_m=value, successes=k, trials=len(selected), success_rate=k/len(selected)))
    write_csv(output / "position_success.csv", position)
    if plots:
        plot_recording(output, records, timewise, report)
    write_json(output / "analysis.json", report)
    return report


def plot_recording(output, records, timewise, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    chosen = np.unique(np.linspace(0, len(records)-1, min(24, len(records))).astype(int))
    for i in chosen:
        data = records[i]["arrays"]
        color = "#158b7b" if int(records[i]["trial"]["success"]) else "#cb5a20"
        tcp = data["tcp_pos_after"]
        axes[0, 0].plot(tcp[:, 0], tcp[:, 1], color=color, alpha=.45, lw=1)
        axes[0, 1].plot(tcp[:, 0], tcp[:, 2], color=color, alpha=.45, lw=1)
        axes[0, 0].scatter(tcp[[0, -1], 0], tcp[[0, -1], 1], color=color, s=8)
        axes[0, 1].scatter(tcp[[0, -1], 0], tcp[[0, -1], 2], color=color, s=8)
    for r in records:
        data = r["arrays"]
        t = data["episode_step"][:, 0] * float(data["control_dt_s"])
        axes[1, 0].plot(t, data["object_pos_after"][:, 2], color="#158b7b" if int(r["trial"]["success"]) else "#cb5a20", alpha=.08)
    x, y = [float(r["trial"]["x"]) for r in records], [float(r["trial"]["y"]) for r in records]
    axes[1, 1].scatter(x, y, c=[int(r["trial"]["success"]) for r in records], cmap="RdYlGn", vmin=0, vmax=1, s=9)
    axes[0, 0].set(title=f"TCP XY: {len(chosen)} evenly selected trial IDs", xlabel="X (m)", ylabel="Y (m)")
    axes[0, 1].set(title="TCP XZ: same selected trials", xlabel="X (m)", ylabel="Z (m)")
    axes[1, 0].set(title="Object heights: all trials", xlabel="Episode time (s)", ylabel="Center Z (m)")
    axes[1, 1].set(title="Initial positions: green success, red failure", xlabel="Initial X (m)", ylabel="Initial Y (m)")
    fig.suptitle("Recorded trajectories: teal = success, orange = failure")
    for ext in ("png", "pdf"):
        fig.savefig(output / f"trajectories.{ext}", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    steps = [r["episode_step"] for r in timewise]
    for key, label in (("requested_action_rms_spread", "Requested action"), ("executed_command_rms_spread", "Clipped command")):
        axes[0, 0].plot(steps, [np.nan if r[key] is None else r[key] for r in timewise], label=label)
    axes[0, 0].set(title="Action spread across active trials", ylabel="RMS (normalized command units)")
    axes[0, 0].legend()
    axes[0, 1].plot(steps, [np.nan if r["tcp_m_rms_spread"] is None else r["tcp_m_rms_spread"]*1000 for r in timewise])
    axes[0, 1].set(title="TCP trajectory spread", ylabel="RMS (mm)")
    axes[1, 0].plot(steps, [np.nan if r["finger_joint_m_rms_spread"] is None else r["finger_joint_m_rms_spread"]*1000 for r in timewise])
    axes[1, 0].set(title="Finger position spread", ylabel="RMS (mm)")
    axes[1, 1].plot(steps, [r["n_active"] for r in timewise])
    axes[1, 1].set(title="Cohort size: decreases after episode termination", ylabel="Active trials")
    for ax in axes.flat:
        ax.set_xlabel("Episode control step")
        ax.set_ylim(bottom=0)
        ax.axvline(report["shared_prefix_steps"], color="gray", ls="--", lw=1)
        ax.grid(alpha=.2)
    fig.suptitle("Similarity diagnostics (dashed line: end of the all-trial shared prefix)")
    for ext in ("png", "pdf"):
        fig.savefig(output / f"trajectory_spread.{ext}", dpi=180)
    plt.close(fig)
