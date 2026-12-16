"""Evaluate a checkpoint: v3 uses 1300 positions; retained v0/v1/v2 use 800."""

import argparse
import csv
import sys
import traceback
from pathlib import Path
import _bootstrap  # noqa: F401
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--occlusion_grid", help="Optional task-matched grid1300.csv or legacy grid800.csv")
parser.add_argument("--record_trajectories", action="store_true", help="Store per-trial pre/post-physics NPZ traces")
parser.add_argument("--record_alpha", action="store_true", help="Save per-decision supported policy gate values and trial summaries")
parser.add_argument("--replay_trajectory", help="Replay one recorded NPZ command sequence over the task grid")
parser.add_argument("--replay_padding", choices=("zero", "last"), default="zero",
                    help="Commands after a short reference sequence ends; explicitly recorded in metadata")
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--rounds", type=int, default=1)
parser.add_argument("--seed", type=int, default=42, help="Evaluation schedule seed, not training seed")
parser.add_argument("--output", help="New evaluation directory; existing directories are rejected")
parser.add_argument("--gui", action="store_true", help="Explicitly enable the viewport")
parser.add_argument("--reference_execution", action="store_true",
                    help="Disable evaluation caches and batched snapshots for comparison")
parser.add_argument("--profile_performance", action="store_true",
                    help="Synchronize CUDA at stage boundaries and save diagnostic timings (adds overhead)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.rounds < 1 or args.num_envs < 1:
    parser.error("rounds and num_envs must be positive")
_bootstrap.configure_launcher(args)
if args.record_alpha:
    _spec = _bootstrap.offline_module("protocol").ALL_TASKS[args.task]
    _method = _bootstrap.offline_module("methods").get_method(_spec.policy_variant)
    if not (_spec.modality == "VTP" and (_method is None or getattr(_method, "SUPPORTS_ALPHA_RECORDING", False))):
        parser.error("--record_alpha requires original VTP or a method that exposes gate diagnostics")
app = AppLauncher(args).app


def main():
    import gymnasium as gym
    import torch
    from skrl.utils.spaces.torch import flatten_tensorized_space, tensorize_space
    from isaaclab_rl.skrl import SkrlVecEnvWrapper
    import tacex_tasks  # noqa: F401
    from tacex_tasks.paper_grasping.runtime import (
        restored_cfg, seed_everything, new_output, build_agent, assert_scene, warmup,
    )
    from tacex_tasks.paper_grasping.artifacts import code_identity, file_hash, json_hash, write_json
    from tacex_tasks.paper_grasping.protocol import schedule_for_version, REWARD_PROTOCOLS, episode_steps
    from tacex_tasks.paper_grasping.evaluation import load_grid_labels, aggregate
    from tacex_tasks.paper_grasping.trajectory import TrajectoryRecorder, ReplayActions, actor_proprio_inputs
    from tacex_tasks.paper_grasping.alpha_recording import AlphaRecorder, decision_diagnostics
    from tacex_tasks.paper_grasping.evaluation_performance import (
        configure_evaluation_performance, EvaluationTimer,
    )

    cfg, configuration, manifest = restored_cfg(args.task, args.checkpoint, evaluation=True,
        num_envs=args.num_envs, device=args.device, rounds=args.rounds, eval_seed=args.seed)
    seed_everything(args.seed)
    if args.output:
        output = Path(args.output).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=False)
    else:
        output = new_output("evaluation", args.task)
    raw = gym.make(args.task, cfg=cfg)
    metadata = dict(task_id=args.task, spec=manifest["spec"], seed=args.seed, training_seed=manifest["seed"],
        checkpoint=str(Path(args.checkpoint).resolve()), checkpoint_sha256=file_hash(args.checkpoint),
        encoder_sha256=file_hash(cfg.encoder_artifact),
        predictor_sha256=manifest["files"].get("params/occlusion_predictor.pt"),
        occlusion_grid=str(Path(args.occlusion_grid).resolve()) if args.occlusion_grid else None,
        occlusion_grid_sha256=file_hash(args.occlusion_grid) if args.occlusion_grid else None,
        scene_hash=manifest["scene_hash"], code=code_identity(), raw_command=sys.argv,
        rounds=args.rounds, num_envs=args.num_envs, deterministic=True,
        first_contact_definition=("any_gelsight_contact_area_above_threshold; not target-specific"
                                  if cfg.reward_version == 1 else "not measured in no-contact protocol"),
        reward_protocol=REWARD_PROTOCOLS[cfg.reward_version],
        success_definition=dict(terminates_episode=cfg.success_terminates_episode,
            hold_steps=cfg.success_hold_steps, reference_mode=cfg.lift_reference_mode,
            lift_reference_height_m=cfg.lift_reward_start_height, success_height_m=cfg.success_height,
            lift_delta_m=cfg.success_lift_delta if cfg.reward_version >= 3 else None,
            max_episode_steps=episode_steps(cfg.reward_version)),
        training_xy_bounds=list(cfg.train_xy_bounds))
    rows, recorder, alpha_recorder, timer = [], None, None, None
    try:
        base = raw.unwrapped
        metadata["execution_optimizations"] = configure_evaluation_performance(
            base, enabled=not args.reference_execution)
        metadata["perception_execution"] = base.perception_execution
        assert_scene(base, manifest)
        labels = load_grid_labels(args.occlusion_grid, base.scene_hash, cfg.object_name,
                                 cfg.reward_version) if args.occlusion_grid else None
        schedule = schedule_for_version(args.rounds, args.seed, cfg.reward_version)
        metadata["grid_points"] = len(schedule) // args.rounds
        write_json(output / "schedule.json", schedule)
        metadata["schedule_sha256"] = json_hash(schedule)
        metadata["action_source"] = "recorded_sequence" if args.replay_trajectory else "policy"
        metadata["control_dt_s"] = base.step_dt
        metadata["action_scales"] = [cfg.action_scale] * 4 + [cfg.gripper_action_scale]
        metadata["record_alpha"] = args.record_alpha
        metadata["joint_names"] = list(base._robot.joint_names)
        metadata["finger_joint_indices"] = [int(i) for i in base._finger_joint_ids]
        replay = ReplayActions(args.replay_trajectory, metadata, control_dt=base.step_dt,
                               action_scales=metadata["action_scales"], padding=args.replay_padding) if args.replay_trajectory else None
        if replay:
            metadata["replay"] = replay.metadata()
        write_json(output / "env.json", cfg.to_dict())
        write_json(output / "metadata.json", metadata)
        wrapped = SkrlVecEnvWrapper(raw, ml_framework="torch")
        agent = build_agent(wrapped, configuration, training=False, manifest=manifest)
        agent.init(trainer_cfg={"timesteps": len(schedule) * episode_steps(cfg.reward_version)})
        agent.load(args.checkpoint)
        agent.set_running_mode("eval")
        agent.set_mode("eval")
        if "spatial_tactile" in manifest:
            metadata["spatial_tactile"] = manifest["spatial_tactile"]
        if "visual_pretraining" in manifest:
            from tacex_tasks.paper_grasping.artifacts import state_hash
            frozen_hash = state_hash(base.encoders.vision.state_dict())
            if frozen_hash != manifest["visual_pretraining"]["vision_state_hash"]:
                raise ValueError("Frozen pretrained visual state differs from the training run")
            metadata["visual_pretraining"] = dict(manifest["visual_pretraining"],
                evaluation_vision_state_hash=frozen_hash)
            write_json(output / "metadata.json", metadata)
        if "visual_encoder" in manifest:
            from tacex_tasks.paper_grasping.artifacts import state_hash
            metadata["visual_encoder"] = dict(manifest["visual_encoder"],
                trained_state_sha256=state_hash(agent.policy.vision_encoder.state_dict()),
                initialization_artifact_sha256=metadata["encoder_sha256"])
            write_json(output / "metadata.json", metadata)
        wrapped.reset()
        obs = warmup(raw)["policy"]
        states = flatten_tensorized_space(tensorize_space(wrapped.observation_space, obs, device=wrapped.device))
        if args.record_alpha:
            alpha_recorder = AlphaRecorder(output, metadata, schedule, control_dt=base.step_dt)
        if args.record_trajectories:
            recorder = TrajectoryRecorder(output, metadata, schedule, control_dt=base.step_dt,
                                          action_scales=metadata["action_scales"])
            base._trajectory_recorder = recorder
        print(f"[PAPER] Evaluation output: {output}; action_source={metadata['action_source']} "
              f"record_trajectories={args.record_trajectories}", flush=True)
        fields = ("trial_index", "round_index", "grid_index", "x", "y", "reset_seed", "env_id", "success",
                  "terminated", "truncated", "episode_steps", "max_height", "first_contact_step",
                  "tcp_path_length_m", "termination_reason", "initial_occlusion")
        with (output / "trials.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            step = 0
            timer = EvaluationTimer(base.device, detailed=args.profile_performance)
            timer.instrument(base)
            while app.is_running() and len(rows) < len(schedule):
                with torch.inference_mode():
                    with timer.stage("policy"):
                        _, _, policy_outputs = agent.act(states, timestep=step,
                            timesteps=len(schedule) * episode_steps(cfg.reward_version))
                    policy_actions = policy_outputs["mean_actions"]
                    actions = (torch.as_tensor(replay.at(base.episode_length_buf.cpu().numpy()), device=base.device,
                                               dtype=policy_actions.dtype) if replay else policy_actions)
                    with timer.stage("decision_recording"):
                        if alpha_recorder:
                            alpha_recorder.record(base._trials, decision_diagnostics(policy_outputs,
                                base.episode_length_buf,
                                base._can.data.root_pos_w[:, 2] - base.scene.env_origins[:, 2]))
                        if recorder:
                            raw_proprio, normalized_proprio = actor_proprio_inputs(agent, states, wrapped.observation_space)
                            base.begin_trajectory_step(actions, policy_actions, raw_proprio, normalized_proprio)
                    with timer.stage("environment_step"):
                        states, _, _, _, _ = wrapped.step(actions)
                with timer.stage("trial_output"):
                    completed = base.pop_completed()
                    for row in completed:
                        row["initial_occlusion"] = labels[row["grid_index"]] if labels is not None else None
                    rows.extend(completed)
                    writer.writerows(completed)
                    if completed:
                        stream.flush()
                        print(f"[PAPER] completed={len(rows)}/{len(schedule)}", flush=True)
                step += 1
            stream.flush()
        metadata["performance"] = timer.finish(step, rows, base.num_envs)
        write_json(output / "performance.json", metadata["performance"])
        if recorder:
            metadata["trajectories"] = recorder.finalize(rows)
            write_json(output / "metadata.json", metadata)
        if alpha_recorder:
            metadata["alpha_recording"] = alpha_recorder.finalize(rows)
            write_json(output / "metadata.json", metadata)
        write_json(output / "metadata.json", metadata)
        aggregate(rows, schedule, output, metadata)
        print(f"[PAPER] Evaluation complete: {output}", flush=True)
    except BaseException as error:
        write_json(output / "summary.json", {**metadata, "complete": False, "completed_trials": len(rows),
            "error_type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc()})
        raise
    finally:
        if timer is not None:
            timer.close()
        try:
            if recorder:
                recorder.close()
        finally:
            try:
                if alpha_recorder:
                    alpha_recorder.close()
            finally:
                raw.close()


try:
    main()
except BaseException:
    # Kit shutdown may obscure the original exception; print it before closing.
    traceback.print_exc()
    raise
finally:
    app.close()
