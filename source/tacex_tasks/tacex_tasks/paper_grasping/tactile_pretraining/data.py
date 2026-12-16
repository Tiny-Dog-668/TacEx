"""Event selection, compact per-episode records and leakage-free spatial splits."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..artifacts import file_hash, verify_code, write_json
from ..protocol import SENSORS, TRAIN_BOUNDS, evaluation_grid
from ..visual_pretraining.data import spatial_splits

DATASET = 'paper_taxim_touch_v1'
STRATEGIES = ('50000', '100000', '200000', 'perturbed')
OBJECT_WEIGHTS = {'Cube': 30, 'Cuboid': 30, 'Cylinder': 40}
# Binary shards are read-only memory maps. RGB stays exactly as seen by PPO.
ROW = np.dtype([('rgb', '<f4', (3, 96, 128)), ('mask', 'u1', (1536,)),
                ('area', '<f4'), ('center', '<f4', (2,)), ('depth_mm', '<f4'),
                ('height_mm', '<f4'), ('map', '<f4', (192,)), ('ratio', '<f4'),
                ('episode', '<i4'), ('step', '<i4'), ('sensor', 'u1')])


def allocate(count, weights):
    scaled = count*np.asarray(weights, dtype=float)/sum(weights)
    counts = np.floor(scaled).astype(int)
    for i in np.argsort(counts-scaled, kind='stable')[:count-sum(counts)]:
        counts[i] += 1
    return counts.tolist()


def schedule(count, objects, seed):
    rng = np.random.default_rng(seed)
    excluded = {(round(float(np.float32(x)), 8), round(float(np.float32(y)), 8)) for _, x, y in evaluation_grid(4)}
    rows = []
    for obj, n in zip(objects, allocate(count, [OBJECT_WEIGHTS[o] for o in objects])):
        strategies = np.repeat(STRATEGIES, allocate(n, [15, 25, 40, 20]))
        rng.shuffle(strategies)
        x0, x1, y0, y1 = TRAIN_BOUNDS
        for strategy in strategies:
            while True:
                x, y = float(np.float32(rng.uniform(x0, x1))), float(np.float32(rng.uniform(y0, y1)))
                key = (round(x, 8), round(y, 8))
                if key not in excluded:
                    excluded.add(key)
                    break
            rows.append(dict(trial_index=len(rows), x=x, y=y, object_name=obj, strategy=str(strategy)))
    return rows


def selected_steps(area, ratios, rng, threshold):
    """One sensor, one episode. Keep transition windows in addition to background samples."""
    contact = area > 0
    events = np.flatnonzero(contact != np.r_[False, contact[:-1]])
    keep = set()
    for t in events:
        keep.update(range(max(0, t-3), min(len(area), t+4)))
    keep.update(np.flatnonzero(contact & (np.arange(len(area)) % 5 == 0)))
    keep.update(np.flatnonzero(np.abs(np.diff(ratios, prepend=ratios[0])) >= threshold))
    empty = np.flatnonzero(~contact)
    keep.update(rng.choice(empty, size=min(2, len(empty)), replace=False))
    return sorted(keep)


def targets(mask):
    """[N,96,128] bool -> area, normalized pixel centroid (x,y), 12x16 occupancy."""
    n = len(mask)
    mass = mask.sum((1, 2))
    x = mask.sum(1) @ np.linspace(-1, 1, 128)
    y = mask.sum(2) @ np.linspace(-1, 1, 96)
    centers = np.stack((x, y), 1) / np.maximum(mass[:, None], 1)
    return mass / (96*128), centers, mask.reshape(n, 12, 8, 16, 8).mean((2, 4)).reshape(n, 192)


def episode_rows(frames, trial, heights, seed, threshold, limit):
    # Frames are pre-action snapshots [time,4,...], never the next reset observation.
    rgb, packed, depths, ratios = map(np.stack, zip(*frames))
    masks = np.unpackbits(packed, axis=-1).reshape(len(frames), 4, 96, 128).astype(bool)
    rng = np.random.default_rng([seed, trial['trial_index']])
    areas = masks.mean((2, 3))
    indices = [(t, s) for s in range(4) for t in selected_steps(areas[:, s], ratios[:, s], rng, threshold)]
    if limit and len(indices) > limit:
        indices = [indices[i] for i in sorted(rng.choice(len(indices), limit, replace=False))]
    t, s = np.asarray(indices).T
    result = np.empty(len(t), dtype=ROW)
    result['step'], result['sensor'], result['episode'] = t, s, trial['trial_index']
    result['rgb'], result['mask'], result['ratio'] = rgb[t, s], packed[t, s], ratios[t, s]
    result['depth_mm'], result['height_mm'] = depths[t, s], np.asarray(heights)[s]
    result['area'], result['center'], result['map'] = targets(masks[t, s])
    if (not all(np.isfinite(result[k]).all() for k in ('rgb', 'depth_mm', 'height_mm', 'ratio'))
            or np.any(result['height_mm'] <= 0) or np.any(result['depth_mm'] < 0)
            or np.any(result['depth_mm'] > result['height_mm']+1e-4)
            or np.any((result['area'] > 0) & (result['depth_mm'] <= 0))):
        raise ValueError('Invalid or misaligned Taxim RGB, depth or contact mask')
    return result


def finalize(root, meta, episodes):
    episodes.sort(key=lambda row: row['trial_index'])
    if [e['trial_index'] for e in episodes] != list(range(len(meta['schedule']))):
        raise ValueError('Missing or duplicated episodes')
    splits = spatial_splits([(e['x'], e['y']) for e in episodes], meta['seed'])
    counts = Counter()
    for e in episodes:
        for i, n in enumerate(e['sensor_counts']):
            counts[SENSORS[i]] += n
    per_sensor = np.sum([e['sensor_contacts'] for e in episodes], axis=0)
    meta['sensor_contacts'] = dict(zip(SENSORS, per_sensor.tolist()))
    if not any(e['contacts'] for e in episodes):
        raise ValueError('Collection has no positive contacts')
    meta.update(complete=True, episodes=episodes, splits=splits, sensor_counts=dict(counts),
                samples=sum(counts.values()), contacts=sum(e['contacts'] for e in episodes))
    write_json(root/'metadata.json', meta)


class TouchData(Dataset):
    def __init__(self, root):
        self.root = Path(root).resolve()
        m = self.meta = json.loads((self.root/'metadata.json').read_text())
        if m.get('kind') != DATASET or not m.get('complete'):
            raise ValueError('Expected complete tactile dataset')
        verify_code(m['code'])
        self.shards, self.index = {}, []
        split = spatial_splits([(e['x'], e['y']) for e in m['episodes']], m['seed'])
        if m['splits'] != split:
            raise ValueError('Inconsistent spatial splits')
        self.ids = {k: [] for k in split}
        for name, episodes in split.items():
            for eid in episodes:
                entry = m['episodes'][eid]
                obj = entry['object_name']
                if obj not in self.shards:
                    path = self.root / (obj+'.bin')
                    if file_hash(path) != m['sources'][obj]['sha256']:
                        raise ValueError('Tactile shard hash mismatch')
                    self.shards[obj] = np.memmap(path, dtype=ROW, mode='r')
                lo, n = entry['offset'], sum(entry['sensor_counts'])
                part = self.shards[obj][lo:lo+n]
                if not n or len(part) != n or not (part['episode'] == eid).all():
                    raise ValueError('Corrupt episode boundaries')
                self.ids[name].extend(range(len(self.index), len(self.index)+n))
                self.index.extend((obj, i) for i in range(lo, lo+n))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        obj, i = self.index[index]
        row = self.shards[obj][i]
        return {k: torch.from_numpy(np.atleast_1d(v).copy()) for k, v in dict(
            rgb=row['rgb'], area=row['area'], center=row['center'], map=row['map'],
            depth=row['depth_mm']/row['height_mm'], height_mm=row['height_mm']).items()}
