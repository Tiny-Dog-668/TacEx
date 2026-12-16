"""Train one paper experiment. Run inside the installed Isaac Lab Python environment."""

import argparse
import sys
import traceback
import _bootstrap  # noqa: F401
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", required=True)
parser.add_argument("--num_envs", type=int)
parser.add_argument("--seed", type=int)
parser.add_argument("--timesteps", type=int, default=200000)
parser.add_argument("--reward_log_interval", type=int, default=200,
                    help="Print raw reward window means every N vector steps; 0 disables printing")
parser.add_argument("--checkpoint", help="Explicit paper checkpoint to resume; old checkpoints are rejected")
parser.add_argument("--occlusion_predictor", default="")
parser.add_argument("--encoder_artifact", default="")
parser.add_argument("--visual_memory_profile", choices=("throughput","checkpointed"),
                    help="VisualPosAux execution profile; resume retains saved settings unless explicit")
parser.add_argument("--gui", action="store_true", help="Explicitly enable the viewport (training is headless by default)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.timesteps < 1 or (args.num_envs is not None and args.num_envs < 1):
    parser.error("timesteps and num_envs must be positive")
if args.reward_log_interval < 0:
    parser.error("reward_log_interval must be nonnegative")
_bootstrap.configure_launcher(args)
app = AppLauncher(args).app


def main():
    import gymnasium as gym
    from isaaclab_rl.skrl import SkrlVecEnvWrapper
    import tacex_tasks  # noqa: F401
    from tacex_tasks.paper_grasping.runtime import (
        fresh_cfg, restored_cfg, seed_everything, new_output, save_run, build_agent,
        agent_configuration, assert_scene, checkpoint_steps, make_trainer,
    )

    previous = None
    if args.checkpoint:
        cfg, configuration, previous = restored_cfg(args.task, args.checkpoint,
                                                    num_envs=args.num_envs, device=args.device)
        if args.seed is not None and args.seed != cfg.seed:
            raise ValueError("Resume must keep the original training seed")
        if args.occlusion_predictor or args.encoder_artifact:
            raise ValueError("Resume restores predictor/encoders from the saved run")
    else:
        cfg = fresh_cfg(args.task, seed=args.seed if args.seed is not None else 42,
                        num_envs=args.num_envs if args.num_envs is not None else 128,
                        device=args.device, predictor=args.occlusion_predictor, encoder=args.encoder_artifact)
        configuration = agent_configuration(cfg.modality, getattr(cfg, "policy_variant", "default"))
    start = checkpoint_steps(args.checkpoint) if args.checkpoint else 0
    if args.visual_memory_profile:
        from tacex_tasks.paper_grasping.methods.visual_pos_aux.memory_profiles import configure_memory_profile
        configure_memory_profile(configuration,args.visual_memory_profile)
    if start >= args.timesteps:
        raise ValueError("--timesteps must exceed checkpoint completed_steps")
    seed_everything(cfg.seed)
    raw = gym.make(args.task, cfg=cfg)
    try:
        if previous:
            assert_scene(raw.unwrapped, previous)
        run = new_output("training", args.task)
        configuration["seed"] = cfg.seed
        configuration["trainer"]["timesteps"] = args.timesteps
        configuration["console"] = {"reward_log_interval": args.reward_log_interval}
        manifest = save_run(raw.unwrapped, configuration, run, sys.argv, args.timesteps, args.checkpoint)
        wrapped = SkrlVecEnvWrapper(raw, ml_framework="torch")
        agent = build_agent(wrapped, configuration, training=True, run_dir=run, manifest=manifest)
        trainer = make_trainer(wrapped, agent, timesteps=args.timesteps, start=start, headless=args.headless)
        if args.checkpoint:
            agent.load(args.checkpoint)
            # Resumed weights belong to the old run, future checkpoints to the new run.
            from tacex_tasks.paper_grasping.artifacts import json_hash
            agent.bind_manifest(json_hash(manifest))
        print(f"[PAPER] task={args.task} start={start} target={args.timesteps} run={run} "
              f"headless={args.headless} xy_bounds={cfg.train_xy_bounds} "
              f"episode_steps={round(cfg.episode_length_s / raw.unwrapped.step_dt)} "
              f"perception={raw.unwrapped.perception_execution}", flush=True)
        trainer.train()
        target = run / "checkpoints" / f"agent_{args.timesteps}.pt"
        target.parent.mkdir(exist_ok=True)
        agent.save(str(target))
        print(f"[PAPER] Final checkpoint: {target}", flush=True)
    finally:
        raw.close()


try:
    main()
except BaseException:
    # Kit fast shutdown can exit before Python prints the active exception.
    traceback.print_exc()
    raise
finally:
    app.close()
