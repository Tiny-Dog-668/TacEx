"""Isolated Cylinder check. Run only outside a scheduled training or evaluation window."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

import _bootstrap


def idle():
    processes = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
    if processes.strip():
        raise SystemExit('GPU busy. Spatial smoke skipped. Active compute PID(s): '+processes.strip())


def run(pool):
    idle()
    sys.path.insert(0, str(_bootstrap.REPO))
    from training_dashboard.catalog import Catalog
    catalog = Catalog(_bootstrap.REPO)
    root = _bootstrap.REPO/'logs/paper_grasping/diagnostics'/datetime.now().strftime('spatial_%Y%m%d_%H%M%S_%f')
    root.mkdir(parents=True, exist_ok=False)
    print(f'[SPATIAL] isolated output={root}', flush=True)

    def launch(script, *options):
        idle()
        subprocess.run([sys.executable, '-u', str(Path(__file__).with_name(script)), *map(str, options)], check=True)

    launch('prepare_tactile_pretraining.py', '--profile', 'smoke', '--num_envs', 4, '--output', root/'data')
    launch('pretrain_tactile_encoder.py', '--dataset', root/'data', '--epochs', 2, '--batch_size', 32,
           '--pool', pool, '--output', root/'training', '--export_dir', root/'exports')
    suffix, pair = ('', 'A1/A2') if pool == '1x1' else ('-Spatial', 'B1/B2')
    reports = []
    for key in ('Visual', 'Dual'):
        task = f'TacEx-Paper-VTP-{key}Pretrained{suffix}-Downsample32-Drawer-Occlusion-Cylinder-v3'
        cfg = catalog.defaults(task)
        if not cfg['occlusion_predictor']:
            raise FileNotFoundError('Missing Cylinder predictor')
        encoder = cfg['encoder_artifact'] if key == 'Visual' else root/'exports/Cylinder/encoders.pt'
        launch('smoke_spatial.py', '--task', task, '--output', root/key,
               '--pool', pool, '--encoder', encoder, '--predictor', cfg['occlusion_predictor'])
        reports.append(json.loads((root/key/'verified.json').read_text()))
    a, b = reports
    if (a['state_hash'] != b['initial_hash'] or a['state_hash'] == b['state_hash']
            or a['vision_state_hash'] != b['vision_state_hash']):
        raise ValueError(f'Unpaired {pair} weights')
    print(f'[SPATIAL] PASS paired Cylinder {pair}: {root}', flush=True)


def verify(args):
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, enable_cameras=True).app
    try:
        import gymnasium as gym
        import torch
        import tacex_tasks  # noqa: F401
        from isaaclab_rl.skrl import SkrlVecEnvWrapper
        from tacex_tasks.paper_grasping import runtime as rt
        from tacex_tasks.paper_grasping.artifacts import state_hash, write_json
        from tacex_tasks.paper_grasping.tactile_pretraining.artifact import spatial_encoders
        cfg = rt.fresh_cfg(args.task, num_envs=2, encoder=args.encoder, predictor=args.predictor)
        configuration = rt.agent_configuration('VTP', cfg.policy_variant)
        configuration['trainer']['timesteps'] = steps = 128
        rt.seed_everything(cfg.seed)
        raw = gym.make(args.task, cfg=cfg)
        try:
            base = raw.unwrapped
            args.output.mkdir()
            manifest = rt.save_run(base, configuration, args.output, sys.argv, steps)
            wrapped = SkrlVecEnvWrapper(raw, ml_framework='torch')
            agent = rt.build_agent(wrapped, configuration, training=True, run_dir=args.output, manifest=manifest)
            trainer = rt.make_trainer(wrapped, agent, timesteps=steps, headless=True)
            before = state_hash(base.encoders.state_dict())
            trainer.train()
            if not agent.optimizer.state or state_hash(base.encoders.state_dict()) != before:
                raise ValueError('No PPO update or frozen weights changed')
            cp = args.output/'checkpoints/agent_128.pt'
            cp.parent.mkdir(exist_ok=True)
            agent.save(str(cp))
            restored, settings, report = rt.restored_cfg(args.task, cp, evaluation=True)
            if cfg.policy_variant == 'vtp_visual_pretrained':
                from tacex_tasks.paper_grasping.encoders import SelectiveEncoders
                enc = SelectiveEncoders('VTP', artifact=restored.encoder_artifact)
                meta = dict(state_hash=state_hash(enc.tactile.state_dict()),
                            vision_state_hash=state_hash(enc.vision.state_dict()))
            else:
                meta = report['spatial_tactile']
                enc = spatial_encoders(restored.encoder_artifact, 'Cylinder', base.scene_hash, meta['mode'],
                                       pool_size=1 if args.pool == '1x1' else 4)
            if state_hash(enc.state_dict()) != before or rt.checkpoint_steps(cp) != steps:
                raise ValueError('Checkpoint or encoder restore failed')
            test = rt.build_agent(wrapped, settings, training=False, manifest=report)
            test.init(trainer_cfg={'timesteps': steps})
            test.load(str(cp))
            test.set_running_mode('eval')
            test.set_mode('eval')
            with torch.inference_mode():
                states, _ = wrapped.reset()
                actions = test.act(states, 0, steps)[2]['mean_actions']
                if actions.shape != (2, 5) or not torch.isfinite(actions).all():
                    raise ValueError('Invalid restored actions')
            write_json(args.output/'verified.json', meta)
        finally:
            raw.close()
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('task', 'encoder', 'predictor'):
        parser.add_argument('--'+name, help=argparse.SUPPRESS)
    parser.add_argument('--output', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--pool', choices=['1x1', '4x4'], default='4x4',
                        help='Cylinder pair to validate: A1/A2 (1x1) or B1/B2 (4x4)')
    args = parser.parse_args()
    verify(args) if args.task else run(args.pool)
