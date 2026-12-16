"""Bounded-memory datasets and spatially grouped splits for visual pretraining."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..artifacts import file_hash, verify_code
from ..protocol import TRAIN_BOUNDS

DATASET_KIND = 'paper_static_visual_position_occlusion'
PREPROCESSING = dict(input_chw=[3, 32, 32], resnet_hw=[224, 224],
    resize='bilinear_align_corners_false', mean=[.485, .456, .406], std=[.229, .224, .225])


def spatial_splits(points, seed=42):
    """Keep each 5-mm initial-XY cell entirely in one 70/15/15 split."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError('Expected finite initial positions [S,2]')
    cells = np.floor((points-np.array([TRAIN_BOUNDS[0], TRAIN_BOUNDS[2]]))/.005).astype(np.int64)
    groups = {}
    for i, cell in enumerate(cells):
        groups.setdefault(tuple(cell), []).append(i)
    keys = sorted(groups)
    if len(keys) < 3:
        raise ValueError('At least three spatial cells are required for independent splits')
    np.random.default_rng(seed).shuffle(keys)
    validation = max(1, round(len(keys)*.15))
    test = max(1, round(len(keys)*.15))
    training = len(keys)-validation-test
    split_keys = dict(train=keys[:training], validation=keys[training:training+validation],
                      test=keys[training+validation:])
    return {name: sorted(i for cell in cells_ for i in groups[cell]) for name, cells_ in split_keys.items()}


class VisualDataset(Dataset):
    def __init__(self, directory):
        self.root = Path(directory).expanduser().resolve()
        self.metadata = json.loads((self.root/'metadata.json').read_text())
        m = self.metadata
        if m.get('kind') != DATASET_KIND or m.get('version') != 1 or not m.get('complete'):
            raise ValueError('Use a complete static visual pretraining dataset')
        if (m.get('preprocessing') != PREPROCESSING
                or m.get('initialization') != 'ResNet18.IMAGENET1K_V1'
                or m.get('label_source') != 'replicator.bounding_box_3d.occlusionRatio'):
            raise ValueError('Dataset preprocessing or geometric target mismatch')
        verify_code(m['code'])
        for name, digest in m['files'].items():
            if file_hash(self.root/name) != digest:
                raise ValueError(f'Dataset hash mismatch: {name}')
        self.rgb = np.load(self.root/'rgb32.npy', mmap_mode='r')
        self.xy = np.load(self.root/'xy.npy', mmap_mode='r')
        self.occlusion = np.load(self.root/'occlusion.npy', mmap_mode='r')
        self.initial_xy = np.load(self.root/'initial_xy.npy', mmap_mode='r')
        count = m['samples']
        for array, shape in ((self.rgb, (count, 3, 32, 32)), (self.xy, (count, 2)),
                             (self.occlusion, (count, 1)), (self.initial_xy, (count, 2))):
            if array.shape != shape or array.dtype != np.float32:
                raise ValueError('Dataset float32 array shape mismatch')
        for start in range(0, count, 1024):
            rgb, xy, occ = self.rgb[start:start+1024], self.xy[start:start+1024], self.occlusion[start:start+1024]
            if (not all(np.isfinite(x).all() for x in (rgb, xy, occ)) or
                    (rgb < 0).any() or (rgb > 1).any() or (occ < 0).any() or (occ > 1).any()):
                raise ValueError('Invalid image, position or occlusion values')
        if m['splits'] != spatial_splits(self.initial_xy, m['seed']):
            raise ValueError('Dataset split does not match spatial groups and seed')

    def __len__(self):
        return self.rgb.shape[0]

    def __getitem__(self, index):
        # Copy one memmapped row, not the full dataset, into writable tensors.
        return tuple(torch.from_numpy(x[index].copy()) for x in (self.rgb, self.xy, self.occlusion))
