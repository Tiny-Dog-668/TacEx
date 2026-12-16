"""Frozen pretrained visual features with the original VTP PPO architecture."""

from pathlib import Path
from ..vtp_weighted_concat.config import (validate, actor_keys, observation_dims, observation_state)

POLICY_VARIANT = 'vtp_visual_pretrained'
ACTOR_CLASS_NAME = 'PaperActor'
ACTOR_INPUT_DIM = 274
FUSION_EQUATION = 'concat(alpha*T+(1-alpha)*Tcross,P)'
TASK_METHOD = 'VTP-VisualPretrained'
USES_BASELINE_OBSERVATIONS = True
REQUIRES_OCCLUSION_PREDICTOR = True
SUPPORTS_ALPHA_RECORDING = True
PRETRAINED_VISUAL = True
RAW_STATE_KEYS = ('aux_occlusion_gt', 'tactile_contact_ratio')
AGENT_CONFIG = Path(__file__).parent/'agents/ppo_vtp.yaml'
ALPHA_SCHEMA = {'alpha': 'tactile-only weight; cross-modal weight=1-alpha', 'equation': FUSION_EQUATION}


def parameters(objects, variant):
    return [dict(object_name=obj, modality='VTP', vision='Downsample32', reward_version=4,
                 policy_variant=variant) for obj in objects]


def task_parameters(objects):
    return parameters(objects, POLICY_VARIANT)


def task_name(spec, name):
    validate(spec.modality, spec.reward_version)
    if spec.object_name not in ('Cube', 'Cuboid', 'Cylinder') or spec.vision != 'Downsample32':
        raise ValueError('VisualPretrained requires the three Downsample32 v3 objects')
    return f'TacEx-Paper-{name}-Downsample32-Drawer-Occlusion-{spec.object_name}-v3'


def task_id(spec):
    return task_name(spec, TASK_METHOD)


def actor_class():
    from ...models import PaperActor
    return PaperActor


def register_task(spec):
    from .registration import register_task as register
    return register(spec)
