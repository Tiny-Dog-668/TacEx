"""Collect paired optical RGB and Taxim geometry from frozen VisualPretrained policies."""

import argparse
from datetime import datetime
from pathlib import Path
import json
import subprocess
import sys

import _bootstrap


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', choices=['pilot', 'full', 'smoke'], default='pilot')
    p.add_argument('--episodes', type=int, help='Total episodes across all objects')
    p.add_argument('--num_envs', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--output', type=Path)
    p.add_argument('--checkpoint', action='append', default=[], metavar='OBJECT:STEP=PATH',
                   help='Select a run by any checkpoint. All three steps must belong to that run.')
    p.add_argument('--delta_ratio', type=float, default=.01)
    p.add_argument('--noise_std', type=float, default=.05)
    p.add_argument('--noise_clip', type=float, default=.15)
    p.add_argument('--max_samples', type=int, help='Global cap apportioned evenly across episodes')
    p.add_argument('--worker', help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.episodes is None:
        args.episodes = dict(pilot=500, full=5000, smoke=20)[args.profile]
    if args.max_samples is None:
        args.max_samples = args.episodes * 40
    if (args.episodes < (4 if args.profile == 'smoke' else 12) or args.num_envs < 1 or args.seed < 0
            or args.max_samples < args.episodes or not 0 < args.delta_ratio <= 1
            or not 0 < args.noise_std <= args.noise_clip <= 1):
        p.error('Invalid episodes, sample cap, seed, environment count or noise settings')
    return args


def prepare(args):
    data = _bootstrap.offline_module('tactile_pretraining.data')
    art = _bootstrap.offline_module('artifacts')
    collection = _bootstrap.offline_module('tactile_pretraining.collection')
    objects = ['Cylinder'] if args.profile == 'smoke' else list(data.OBJECT_WEIGHTS)
    trials = data.schedule(args.episodes, objects, args.seed)
    log = _bootstrap.REPO/'logs/paper_grasping'
    root = (args.output or log/'tactile_pretraining/datasets'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    sources = collection.resolve_sources(log, objects, args.checkpoint)
    settings = {k: v for k, v in vars(args).items() if k not in ('output', 'worker', 'checkpoint')}
    meta = dict(kind=data.DATASET, complete=False, schedule=trials, sources=sources,
                code=art.code_identity(), test_only=args.profile == 'smoke', **settings)
    root.mkdir(parents=True, exist_ok=False)
    art.write_json(root/'metadata.json', meta)
    print(f'[TOUCH] output={root}', flush=True)
    episodes = []
    # A fresh Isaac process per object avoids reusing camera prims from another scene.
    for obj in objects:
        subprocess.run([sys.executable, '-u', __file__, '--worker', obj, '--output', str(root)], check=True)
        result = json.loads((root/(obj+'.json')).read_text())
        sources[obj]['sha256'] = art.file_hash(root/(obj+'.bin'))
        episodes.extend(result)
    art.verify_code(meta['code'])
    data.finalize(root, meta, episodes)
    print(f'[TOUCH] samples={meta["samples"]} contacts={meta["contacts"]} dataset={root}', flush=True)


def worker(args):
    from isaaclab.app import AppLauncher
    root = args.output
    meta = json.loads((root/'metadata.json').read_text())
    if meta['complete']:
        raise ValueError('Refusing to overwrite a complete dataset')
    app = AppLauncher(headless=True, enable_cameras=True, device=meta['device']).app
    try:
        import tacex_tasks  # noqa: F401
        from tacex_tasks.paper_grasping.tactile_pretraining.collection import collect
        collect(app, root, args.worker, meta)
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == '__main__':
    args = parse_args()
    worker(args) if args.worker else prepare(args)
