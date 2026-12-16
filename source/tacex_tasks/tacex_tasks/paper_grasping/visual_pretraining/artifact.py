"""Self-contained provenance for a supervised, permanently frozen visual asset."""

from pathlib import Path
import torch

from ..artifacts import state_hash, verify_code
from ..protocol import ASSET_VERSION
from .data import PREPROCESSING

PRETRAINED_KIND = 'paper_resnet18_position_occlusion_pretrained'


def load_pretrained_metadata(path, object_name, scene_hash=None):
    if not path or not Path(path).is_file():
        raise FileNotFoundError('VisualPretrained requires --encoder_artifact from dual-target visual pretraining')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    metadata = payload.get('visual_pretraining', {})
    if payload.get('version') != ASSET_VERSION or payload.get('modality') != 'VTP' or 'spatial_tactile' in payload:
        raise ValueError('Expected the original visual export')
    validate_visual_source(metadata, object_name, scene_hash)
    weights = payload['state_dict']
    vision = {k.removeprefix('vision.'): v for k, v in weights.items() if k.startswith('vision.')}
    tactile = {k.removeprefix('tactile.'): v for k, v in weights.items() if k.startswith('tactile.')}
    if (state_hash(weights) != payload.get('state_hash')
            or state_hash(vision) != metadata.get('vision_state_hash')
            or state_hash(tactile) != metadata.get('tactile_state_hash')):
        raise ValueError('Pretrained encoder state hash mismatch')
    return metadata


def validate_visual_source(metadata, object_name, scene_hash):
    if (metadata.get('kind') != PRETRAINED_KIND or metadata.get('version') != 1
            or metadata.get('object_name') != object_name
            or metadata.get('preprocessing') != PREPROCESSING
            or metadata.get('targets') != ['env_local_xy', 'geometric_bbox_occlusion_ratio']
            or metadata.get('initialization') != 'ResNet18.IMAGENET1K_V1'
            or metadata.get('heads_transferred') is not False):
        raise ValueError('Pretrained visual object/targets/initialization/preprocessing mismatch')
    if scene_hash is not None and metadata.get('scene_hash') != scene_hash:
        raise ValueError('Pretrained visual scene mismatch')
    verify_code(metadata['code'])
