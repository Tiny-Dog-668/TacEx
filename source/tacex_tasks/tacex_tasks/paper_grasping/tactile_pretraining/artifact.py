"""A2 and B1/B2 initialization and strict, self-contained run snapshots."""

from pathlib import Path

import torch

from ..artifacts import file_hash, json_hash, state_hash, verify_code, write_json
from ..encoders import SelectiveEncoders
from ..visual_pretraining.artifact import load_pretrained_metadata
from .model import SEED, TARGETS, spatial_cnn

KIND = 'paper_spatial_tactile_4x4_v1'
GLOBAL_KIND = 'paper_global_tactile_1x1_v1'


def spatial_encoders(path, obj, scene_hash, mode, *, pool_size=4):
    if mode not in ('visual', 'dual') or not path or not Path(path).is_file():
        raise ValueError('Spatial VTP requires a matching --encoder_artifact')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    meta = payload.get('spatial_tactile')
    initial = spatial_cnn(pool_size)
    kind = GLOBAL_KIND if pool_size == 1 else KIND
    initial_hash = state_hash(initial.state_dict())
    if meta is None:
        if mode != 'visual':
            raise ValueError(f'Dual pretraining requires a {pool_size}x{pool_size} export')
        vision = load_pretrained_metadata(path, obj, scene_hash)
        if pool_size == 1 and vision.get('tactile_state_hash') != initial_hash:
            raise ValueError('A2 must match the original A1 random initialization')
        enc = SelectiveEncoders('VTP', artifact=path)
        enc.tactile = initial
        enc.spatial_tactile = dict(kind=kind, pool_size=pool_size, mode=mode, seed=SEED, frozen_during_ppo=True,
            initial_hash=initial_hash, state_hash=initial_hash, heads_transferred=False,
            object_name=obj, scene_hash=scene_hash, vision_state_hash=vision['vision_state_hash'],
            vision_source_sha256=file_hash(path))
    else:
        # Older B1/B2 snapshots predate the explicit pool_size field.
        if meta.get('pool_size', 4) != pool_size:
            raise ValueError('Tactile pooling mismatch')
        if (meta.get('kind'), meta.get('mode'), meta.get('object_name'), meta.get('scene_hash'),
                meta.get('seed'), meta.get('initial_hash'), meta.get('frozen_during_ppo'),
                meta.get('heads_transferred')) != (kind, mode, obj, scene_hash, SEED, initial_hash, True, False):
            raise ValueError('Spatial tactile method, initialization, object or scene mismatch')
        enc = SelectiveEncoders('VTP', artifact=path, spatial=True, pool_size=pool_size)
        vision = enc.visual_pretraining
        # The nested visual source describes the original 1x1 export, including its old touch hash.
        from ..visual_pretraining.artifact import validate_visual_source
        validate_visual_source(vision, obj, scene_hash)
        if pool_size == 1 and (mode != 'dual' or vision.get('tactile_state_hash') != initial_hash):
            raise ValueError('Global touch requires A2 weights paired with A1')
        if (json_hash(vision['scene']) != scene_hash or
                state_hash(enc.vision.state_dict()) != vision['vision_state_hash'] or
                meta['vision_state_hash'] != vision['vision_state_hash'] or
                state_hash(enc.tactile.state_dict()) != meta.get('state_hash')):
            raise ValueError('Spatial encoder branch hash mismatch')
        if mode == 'visual' and meta['state_hash'] != initial_hash:
            raise ValueError('B1 must use the original random CNN')
        if mode == 'dual':
            if (meta.get('targets') != TARGETS or not meta.get('dataset_sha256')
                    or meta['state_hash'] == initial_hash or not meta.get('checkpoint_sha256')
                    or meta.get('scenes', {}).get(obj) != scene_hash
                    or meta.get('vision_hashes', {}).get(obj) != vision['vision_state_hash']
                    or (not meta.get('test_only') and set(meta['scenes']) != {'Cube', 'Cuboid', 'Cylinder'})):
                raise ValueError('Dual tactile supervision or source mismatch')
            verify_code(meta['code'])
        enc.spatial_tactile = meta
    return enc.requires_grad_(False).eval()


def export_dual(visual, obj, root, shared):
    """Attach the same trained CNN to each object's original frozen vision branch."""
    scene_hash = shared['scenes'][obj]
    pool_size = shared.get('pool_size', 4)
    enc = spatial_encoders(visual, obj, scene_hash, 'visual', pool_size=pool_size)
    if enc.spatial_tactile['vision_state_hash'] != shared['vision_hashes'][obj]:
        raise ValueError('Different visual encoder used for collection and export')
    enc.tactile.load_state_dict(shared['cnn'], strict=True)
    meta = enc.spatial_tactile
    meta.update({k: v for k, v in shared.items() if k != 'cnn'})
    meta.update(mode='dual', state_hash=state_hash(enc.tactile.state_dict()))
    path = Path(root) / obj / 'encoders.pt'
    enc.save(path)
    spatial_encoders(path, obj, scene_hash, 'dual', pool_size=pool_size)
    write_json(path.with_suffix('.json'), dict(meta, scene=enc.visual_pretraining['scene'],
               reward_version=4, file_sha256=file_hash(path)))
    return path
