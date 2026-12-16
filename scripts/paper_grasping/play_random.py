"""Watch a frozen paper policy at random XY positions in parallel environments.

Positions use the saved training bounds. This is continuous visual inspection,
not the fixed-grid evaluation protocol; no grid success report is produced.
"""

import argparse
import traceback

import _bootstrap


def parse_args():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=0,
                        help="Vector control steps; 0 runs until the window closes")
    parser.add_argument("--log_interval", type=int, default=150)
    parser.add_argument("--gui", action="store_true", help="Enable the Isaac Sim viewport")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs < 1 or args.steps < 0 or args.log_interval < 1:
        parser.error("num_envs/log_interval must be positive; steps must be nonnegative")
    _bootstrap.configure_launcher(args)
    return args


def main(args, app):
    import gymnasium as gym
    import torch
    from isaaclab_rl.skrl import SkrlVecEnvWrapper
    from skrl.utils.spaces.torch import flatten_tensorized_space, tensorize_space
    import tacex_tasks  # noqa: F401
    from tacex_tasks.paper_grasping.runtime import (
        restored_cfg, seed_everything, build_agent, assert_scene, warmup,
    )

    # Keep evaluation noise settings and the original checkpoint/scaler checks.
    cfg, configuration, manifest = restored_cfg(
        args.task, args.checkpoint, evaluation=True, num_envs=args.num_envs,
        device=args.device, eval_seed=args.seed,
    )
    # DirectRLEnv seeds its RNG again from cfg.seed during construction.
    cfg.seed = args.seed
    seed_everything(args.seed)
    raw = gym.make(args.task, cfg=cfg)
    try:
        base = raw.unwrapped
        assert_scene(base, manifest)
        # Only position scheduling changes: _reset_idx samples continuous XY
        # from cfg.train_xy_bounds when no grid lanes exist. Disable the grid
        # BEFORE the first reset; keep cfg.evaluation=True (no teacher labels).
        base._lanes = None
        wrapped = SkrlVecEnvWrapper(raw, ml_framework="torch")
        agent = build_agent(wrapped, configuration, training=False, manifest=manifest)
        agent.init(trainer_cfg={"timesteps": args.steps or 1})
        agent.load(args.checkpoint)
        agent.set_running_mode("eval")
        agent.set_mode("eval")
        wrapped.reset()
        obs = warmup(raw)["policy"]
        states = flatten_tensorized_space(
            tensorize_space(wrapped.observation_space, obs, device=wrapped.device))
        print(f"[PAPER RANDOM PLAY] task={args.task} num_envs={args.num_envs} "
              f"seed={args.seed} xy_bounds={cfg.train_xy_bounds} "
              f"max_episode_steps={cfg.max_episode_steps}; "
              "mean actions, no extra action/joint noise; NOT a grid evaluation", flush=True)
        step = completed = successes = 0
        while app.is_running() and (args.steps == 0 or step < args.steps):
            with torch.inference_mode():
                # states: [N, observation_dim]; mean_actions: [N, 5]. The saved
                # running standardizer stays frozen through the eval agent.
                _, _, outputs = agent.act(states, timestep=step, timesteps=args.steps or 1)
                states, _, _, _, _ = wrapped.step(outputs["mean_actions"])
            counts = base.extras.get("paper_episode_counts", {})
            completed += int(counts.get("completed", 0))
            successes += int(counts.get("successes", 0))
            step += 1
            if step % args.log_interval == 0:
                print(f"[PAPER RANDOM PLAY] steps={step} completed={completed} "
                      f"successes={successes} rate={successes / max(completed, 1):.2%}", flush=True)
        print(f"[PAPER RANDOM PLAY] stopped: steps={step} completed={completed} "
              f"successes={successes}", flush=True)
    finally:
        raw.close()


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    args = parse_args()
    app = AppLauncher(args).app
    try:
        main(args, app)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()
