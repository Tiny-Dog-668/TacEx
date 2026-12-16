"""Capture static TiledCamera RGB first, then pose-replay geometric occlusion labels."""

import argparse
from datetime import datetime
from pathlib import Path
import random
import sys
import traceback

import _bootstrap
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--object', choices=('Cube', 'Cuboid', 'Cylinder'), required=True)
parser.add_argument('--num_envs', type=int, default=128)
parser.add_argument('--samples', type=int, default=20000)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--warmup_frames', type=int, default=3)
parser.add_argument('--annotation_batch_size', type=int, default=8,
                    help='Maximum simultaneous auxiliary bbox render products')
parser.add_argument('--output')
parser.add_argument('--gui', action='store_true')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.samples < 10 or args.num_envs < 1 or args.warmup_frames < 1 or args.annotation_batch_size < 1:
    parser.error('samples >= 10, positive num_envs and warmup_frames are required')
args.task = f'TacEx-Paper-VTP-Downsample32-Drawer-Occlusion-{args.object}-v3'
_bootstrap.configure_launcher(args)
app = AppLauncher(args).app


def main():
    import gymnasium as gym
    import numpy as np
    import torch
    from torch.nn import functional as F
    import tacex_tasks  # noqa: F401
    from tacex_tasks.paper_grasping.runtime import fresh_cfg, seed_everything, warmup
    from tacex_tasks.paper_grasping.protocol import TrialLanes, evaluation_grid
    from tacex_tasks.paper_grasping.artifacts import file_hash, write_json, code_identity
    from tacex_tasks.paper_grasping.visual_pretraining.data import DATASET_KIND, PREPROCESSING, spatial_splits
    from tacex_tasks.paper_grasping.visual_pretraining.annotation import CameraBatchBBoxReader

    cfg = fresh_cfg(args.task, seed=args.seed, num_envs=args.num_envs, device=args.device)
    # Use normal VTP sensors/camera tiling. No policy or predictor is loaded.
    # Evaluation disables geometric pseudo-label prediction; replace only its
    # fixed-grid queues with continuous random training positions below.
    cfg.evaluation = True
    cfg.robot_joint_pos_noise = cfg.robot_joint_vel_noise = cfg.action_noise_scale = 0.
    seed_everything(args.seed)
    rng = random.Random(args.seed)
    x0, x1, y0, y1 = cfg.train_xy_bounds
    seen = {(round(x, 8), round(y, 8)) for _, x, y in evaluation_grid(cfg.reward_version)}
    positions = []
    while len(positions) < args.samples:
        point = (round(rng.uniform(x0, x1), 8), round(rng.uniform(y0, y1), 8))
        if point not in seen:
            seen.add(point)
            positions.append(point)
    initial_xy = np.asarray(positions, dtype=np.float32)
    splits = spatial_splits(initial_xy, args.seed)
    output = (Path(args.output).expanduser().resolve() if args.output else
        _bootstrap.REPO/'logs/paper_grasping/visual_pretraining'/args.object/'datasets'/
        datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f'))
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(kind=DATASET_KIND, version=1, complete=False, samples=args.samples,
        object_name=args.object, reward_version=cfg.reward_version,
        num_envs=args.num_envs, seed=args.seed, preprocessing=PREPROCESSING,
        initialization='ResNet18.IMAGENET1K_V1', label_source='replicator.bounding_box_3d.occlusionRatio',
        collection='static_initial_positions', raw_command=sys.argv, code=code_identity(),
        split='5mm_initial_xy_cells_70_15_15', splits=splits, camera_annotation_pass='after_rgb_capture',
        annotation_batch_size=args.annotation_batch_size)
    write_json(output/'metadata.json', metadata)
    raw = reader = None
    arrays = {}
    try:
        raw = gym.make(args.task, cfg=cfg)
        base = raw.unwrapped
        metadata.update(scene=base.scene_identity, scene_hash=base.scene_hash,
                        camera=cfg.to_dict()['third_person_camera'], joint_names=list(base._robot.joint_names))
        base.encoders.save(output/'initial_encoders.pt')
        frames = (args.samples+base.num_envs-1)//base.num_envs
        shapes = dict(rgb32=(args.samples, 3, 32, 32), xy=(args.samples, 2),
                      occlusion=(args.samples, 1), initial_xy=(args.samples, 2),
                      object_root=(frames, base.num_envs, 13), robot_root=(frames, base.num_envs, 13),
                      joint_pos=(frames, base.num_envs, len(base._robot.joint_names)),
                      joint_vel=(frames, base.num_envs, len(base._robot.joint_names)))
        arrays = {name: np.lib.format.open_memmap(output/f'{name}.npy', mode='w+',
                  dtype=np.float32, shape=shape) for name, shape in shapes.items()}
        arrays['initial_xy'][:] = initial_xy
        arrays['occlusion'][:] = np.nan
        base._lanes = TrialLanes([dict(trial_index=i, grid_index=i, x=x, y=y)
                                 for i, (x, y) in enumerate(positions)], base.num_envs)
        for frame in range(frames):
            raw.reset()
            warmup(raw, args.warmup_frames)
            begin, end = frame*base.num_envs, min((frame+1)*base.num_envs, args.samples)
            # Original RGB path, before creating ANY annotation render product.
            rgb = base._rgb(base.third_person_camera.data.output['rgb'], 224, 224)
            rgb32 = F.interpolate(rgb, (32, 32), mode='bilinear', align_corners=False)
            arrays['rgb32'][begin:end] = rgb32[:end-begin].cpu().numpy()
            arrays['xy'][begin:end] = (base._can.data.root_pos_w[:end-begin, :2]
                                      - base.scene.env_origins[:end-begin, :2]).cpu().numpy()
            for name, tensor in (('object_root', base._can.data.root_state_w),
                                 ('robot_root', base._robot.data.root_state_w),
                                 ('joint_pos', base._robot.data.joint_pos),
                                 ('joint_vel', base._robot.data.joint_vel)):
                arrays[name][frame] = tensor.cpu().numpy()
            print(f'[VISUAL DATA] RGB {end}/{args.samples}', flush=True)
        for array in arrays.values():
            array.flush()
        # Only after all RGB samples exist may auxiliary render products be
        # created. Replay ALL lanes, including padded lanes, without physics.
        labeled = 0
        for first in range(0, base.num_envs, args.annotation_batch_size):
            ids = list(range(first, min(first+args.annotation_batch_size, base.num_envs)))
            reader = CameraBatchBBoxReader(base, ids)
            for frame in range(frames):
                def tensor(name):
                    return torch.as_tensor(np.array(arrays[name][frame]), device=base.device)
                base._robot.write_root_state_to_sim(tensor('robot_root'))
                base._robot.write_joint_state_to_sim(tensor('joint_pos'), tensor('joint_vel'))
                base._can.write_root_state_to_sim(tensor('object_root'))
                base.sim.forward()
                for _ in range(args.warmup_frames):
                    base.sim.render()  # Never sim.step(): preserve the captured pose.
                begin, end = frame*base.num_envs, min((frame+1)*base.num_envs, args.samples)
                actual = base._can.data.root_pos_w[:end-begin, :2]-base.scene.env_origins[:end-begin, :2]
                torch.testing.assert_close(actual, torch.as_tensor(np.array(arrays['xy'][begin:end]),
                                           device=base.device), rtol=0, atol=1e-5)
                required = {i: tuple(arrays['xy'][begin+i]) for i in ids if begin+i < end}
                ratios = reader.read(required)  # Missing/invalid labels fail, never become zero.
                for env_id, ratio in ratios.items():
                    arrays['occlusion'][begin+env_id, 0] = ratio
                labeled += len(ratios)
                print(f'[VISUAL DATA] occlusion {labeled}/{args.samples}', flush=True)
            reader.close()
            reader = None
        for array in arrays.values():
            array.flush()
        metadata.update(complete=True, files={f'{name}.npy': file_hash(output/f'{name}.npy') for name in arrays})
        metadata['files']['initial_encoders.pt'] = file_hash(output/'initial_encoders.pt')
        write_json(output/'metadata.json', metadata)
        print(f'[VISUAL DATA] complete; dataset={output}', flush=True)
    except BaseException as error:
        metadata.update(complete=False, error=f'{type(error).__name__}: {error}')
        write_json(output/'metadata.json', metadata)
        raise
    finally:
        if reader is not None:
            reader.close()
        if raw is not None:
            raw.close()


try:
    main()
except BaseException:
    traceback.print_exc()
    raise
finally:
    app.close()
