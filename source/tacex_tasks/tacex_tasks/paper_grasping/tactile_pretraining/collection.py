"""Offline schedule and closed-loop sampling of the unmodified parent policy."""

from pathlib import Path

import numpy as np
import torch

from ..artifacts import file_hash, load_run, verify_code, write_json
from ..protocol import TrialLanes, SENSORS
from .data import episode_rows, ROW

STEPS = (50000, 100000, 200000)


def resolve_sources(log, objects, overrides):
    selected = {}
    for item in overrides:
        key, raw = item.split('=', 1)
        obj, step = key.split(':')
        path = Path(raw).expanduser().resolve()
        if obj not in objects or int(step) not in STEPS or path.name != f'agent_{step}.pt':
            raise ValueError(f'Unexpected checkpoint {item}')
        if selected.setdefault(obj, path.parent) != path.parent:
            raise ValueError('Checkpoints for one object must share the same run')
    result = {}
    for obj in objects:
        task = f'TacEx-Paper-VTP-VisualPretrained-Downsample32-Drawer-Occlusion-{obj}-v3'
        folders = [selected[obj]] if obj in selected else sorted((log/'training'/task).glob('*/checkpoints'), reverse=True)
        folder = next((d for d in folders if all((d/f'agent_{s}.pt').is_file() for s in STEPS)), None)
        if folder is None:
            raise FileNotFoundError(f'No complete 50k/100k/200k run for {task}')
        files = {}
        for step in STEPS:
            path = folder/f'agent_{step}.pt'
            run, manifest = load_run(path, task)
            saved = torch.load(path, map_location='cpu', weights_only=False)
            if int(saved['paper_manifest']['completed_steps']) != step:
                raise ValueError(f'Incorrect step in {path}')
            files[str(step)] = dict(path=str(path), sha256=file_hash(path))
        result[obj] = dict(task=task, checkpoints=files, visual=str(run/'params/encoders.pt'),
                           scene_hash=manifest['scene_hash'], vision_hash=manifest['visual_pretraining']['vision_state_hash'])
    return result


def snapshot(base, sensors):
    # Read buffers *before* the next action. No extra render or physics steps.
    rgb = torch.stack([base._rgb(s.data.output['tactile_rgb'], 96, 128) for s in sensors], 1)
    mask = torch.stack([s.optical_simulator.contact_mask for s in sensors], 1)
    depths = torch.stack([s.indentation_depth for s in sensors], 1)
    # RGB and the renderer mask must correspond to the very same sensor update.
    observed_ratio = (rgb - base._baseline).abs().mean(2).ge(base.cfg.tactile_contact_diff_threshold).float().mean((2, 3))
    if not torch.equal(observed_ratio, base._features['tactile_contact_ratio']):
        raise ValueError('Stale tactile frame relative to the policy input')
    packed = np.packbits(mask.cpu().numpy().reshape(base.num_envs, 4, -1), axis=2)
    return rgb.cpu().numpy(), packed, depths.cpu().numpy(), base._features['tactile_contact_ratio'].cpu().numpy()


def collect(app, root, obj, meta):
    import gymnasium as gym
    from isaaclab_rl.skrl import SkrlVecEnvWrapper
    from skrl.utils.spaces.torch import flatten_tensorized_space, tensorize_space
    from ..runtime import restored_cfg, warmup, seed_everything, build_agent, assert_scene

    verify_code(meta['code'])
    source = meta['sources'][obj]
    checkpoints = source['checkpoints']
    trials = [r for r in meta['schedule'] if r['object_name'] == obj]
    count = min(meta['num_envs'], len(trials))
    cfg, configuration, manifest = restored_cfg(source['task'], checkpoints['200000']['path'],
        evaluation=True, num_envs=count, device=meta['device'])
    seed_everything(meta['seed'])
    raw = gym.make(source['task'], cfg=cfg)
    try:
        base = raw.unwrapped
        assert_scene(base, manifest)
        base._lanes = TrialLanes(trials, count)
        sensors = [getattr(base, 'gsmini_'+key) for key in SENSORS]
        heights = [sensor.cfg.optical_sim_cfg.gelpad_height * 1000 for sensor in sensors]
        for sensor in sensors:
            sensor.optical_simulator.enable_contact_capture()
        wrapped = SkrlVecEnvWrapper(raw, ml_framework='torch')
        agents = {}
        for key, info in checkpoints.items():
            if file_hash(info['path']) != info['sha256']:
                raise ValueError('Source checkpoint changed during collection')
            agent = build_agent(wrapped, configuration, training=False, manifest=manifest)
            agent.init(trainer_cfg={'timesteps': len(trials)*150})
            agent.load(info['path'])
            agent.set_running_mode('eval')
            agent.set_mode('eval')
            agents[key] = agent
        wrapped.reset()
        obs = warmup(raw)['policy']
        states = flatten_tensorized_space(tensorize_space(wrapped.observation_space, obs, device=wrapped.device))
        frames = [[] for _ in range(count)]
        rng = np.random.default_rng(meta['seed'])
        finished = []
        limit, bonus = divmod(meta['max_samples'], meta['episodes'])
        with (root/(obj+'.bin')).open('xb') as stream, torch.inference_mode():
            for step in range(150*((len(trials)+count-1)//count)+1):
                if not app.is_running() or len(finished) == len(trials):
                    break
                actions = torch.zeros((count, 5), device=base.device)
                strategies = [r['strategy'] if r else None for r in base._trials]
                for key, agent in agents.items():
                    ids = [i for i, k in enumerate(strategies) if k == key or (key == '200000' and k == 'perturbed')]
                    if ids:
                        _, _, out = agent.act(states[ids], timestep=step, timesteps=len(trials)*150)
                        actions[ids] = out['mean_actions']
                noisy = [i for i, k in enumerate(strategies) if k == 'perturbed']
                if noisy:
                    noise = rng.normal(0, meta['noise_std'], (len(noisy), 3)).clip(-meta['noise_clip'], meta['noise_clip'])
                    actions[noisy, :3] += torch.as_tensor(noise, device=base.device, dtype=actions.dtype)
                batch = snapshot(base, sensors)
                for i, strategy in enumerate(strategies):
                    if strategy:
                        frames[i].append(tuple(array[i].copy() for array in batch))
                states, _, _, _, _ = wrapped.step(actions)
                for row in base.pop_completed():
                    i = row['env_id']
                    if len(frames[i]) != row['episode_steps']:
                        raise ValueError('Episode data crossed a reset boundary')
                    samples = episode_rows(frames[i], row, heights, meta['seed'], meta['delta_ratio'],
                                           limit + int(row['trial_index'] < bonus))
                    frames[i].clear()
                    row.update(offset=stream.tell()//ROW.itemsize,
                               sensor_counts=np.bincount(samples['sensor'], minlength=4).tolist(),
                               sensor_contacts=np.bincount(samples['sensor'][samples['area'] > 0], minlength=4).tolist(),
                               contacts=int((samples['area'] > 0).sum()))
                    samples.tofile(stream)
                    finished.append(row)
                if step % 100 == 0:
                    print(f'[TOUCH] {obj} {len(finished)}/{len(trials)}', flush=True)
        if len(finished) != len(trials):
            raise RuntimeError('Collection ended before all scheduled episodes completed')
        write_json(root/(obj+'.json'), finished)
    finally:
        raw.close()
