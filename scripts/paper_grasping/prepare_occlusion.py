"""Collect strict bbox pseudo-labels and the versioned 1300/800-point occlusion map."""

import argparse
import random
import sys
from pathlib import Path
import _bootstrap  # noqa: F401
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--object", choices=("Cube", "Cuboid", "Cylinder"), required=True)
parser.add_argument("--task_version", type=int, choices=(0, 1, 2, 3), default=3,
                    help="v3: expanded range/1300 points; v0/v1/v2: original range/800 points")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--samples", type=int, default=4096)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--warmup_frames", type=int, default=3)
parser.add_argument("--output", help="New output directory; existing directories are rejected")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.samples < 10 or args.num_envs < 1 or args.warmup_frames < 1:
    parser.error("samples >= 10, num_envs > 0 and warmup_frames > 0 are required")
args.enable_cameras = True
app = AppLauncher(args).app


def main():
    import gymnasium as gym
    import tacex_tasks  # noqa: F401
    from tacex_tasks.paper_grasping.runtime import fresh_cfg, seed_everything, new_output, warmup
    from tacex_tasks.paper_grasping.protocol import TrialLanes, evaluation_grid
    from tacex_tasks.paper_grasping.bbox import BBoxReader
    from tacex_tasks.paper_grasping.artifacts import file_hash, write_json, code_identity
    from tacex_tasks.paper_grasping.evaluation import write_csv

    task = f"TacEx-Paper-P-Drawer-Occlusion-{args.object}-v{args.task_version}"
    cfg = fresh_cfg(task, num_envs=args.num_envs, seed=args.seed, device=args.device)
    cfg.capture_third_person = True
    cfg.robot_joint_pos_noise = cfg.robot_joint_vel_noise = cfg.action_noise_scale = 0.0
    seed_everything(args.seed)
    if args.output:
        output = Path(args.output).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=False)
    else:
        output = new_output("occlusion", args.object)
    rng = random.Random(args.seed)
    low_x, high_x, low_y, high_y = cfg.train_xy_bounds
    grid = evaluation_grid(cfg.reward_version)
    test_positions = {(round(x, 8), round(y, 8)) for _, x, y in grid}
    random_positions = []
    seen = set(test_positions)
    while len(random_positions) < args.samples:
        xy = (round(rng.uniform(low_x, high_x), 8), round(rng.uniform(low_y, high_y), 8))
        if xy not in seen:
            seen.add(xy)
            random_positions.append((len(random_positions), *xy))
    raw = gym.make(task, cfg=cfg)
    reader = None
    try:
        base = raw.unwrapped
        reader = BBoxReader(base)
        for name, positions in (("random_positions", random_positions), (f"grid{len(grid)}", grid)):
            trials = [dict(trial_index=i, grid_index=i, x=x, y=y) for i, x, y in positions]
            base._lanes = TrialLanes(trials, base.num_envs)
            rows = []
            # Every lane advances once per reset, independent of batching.
            for _ in range((len(trials) + base.num_envs - 1) // base.num_envs):
                raw.reset()
                warmup(raw, args.warmup_frames)
                required = {i: (r["x"], r["y"]) for i, r in enumerate(base._trials) if r is not None}
                ratios = reader.read(required)
                for env_id, ratio in ratios.items():
                    trial = base._trials[env_id]
                    rows.append(dict(grid_index=trial["grid_index"], x=trial["x"], y=trial["y"],
                                     occlusion_ratio=ratio))
                print(f"[PAPER] {args.object}/{name}: {len(rows)}/{len(trials)}", flush=True)
            rows.sort(key=lambda row: row["grid_index"])
            if [r["grid_index"] for r in rows] != list(range(len(trials))):
                raise RuntimeError("Incomplete label scan")
            csv_path = output / f"{name}.csv"
            write_csv(csv_path, rows)
            write_json(csv_path.with_suffix(".json"), dict(kind=name, rows=len(rows), object_name=args.object,
                seed=args.seed, scene=base.scene_identity, scene_hash=base.scene_hash, code=code_identity(),
                task_id=task, reward_version=cfg.reward_version, train_xy_bounds=list(cfg.train_xy_bounds),
                raw_command=sys.argv, label="Replicator.bounding_box_3d.occlusionRatio",
                csv_sha256=file_hash(csv_path)))
        print(f"[PAPER] Labels ready: {output}", flush=True)
    finally:
        try:
            if reader:
                reader.close()
        finally:
            raw.close()


try:
    main()
finally:
    app.close()
