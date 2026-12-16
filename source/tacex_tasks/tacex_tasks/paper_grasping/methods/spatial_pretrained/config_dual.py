"""VTP with a frozen 4x4 pooled tactile encoder."""

from pathlib import Path
from ..visual_pretrained.config import (
    ACTOR_CLASS_NAME, ACTOR_INPUT_DIM, FUSION_EQUATION, USES_BASELINE_OBSERVATIONS,
    REQUIRES_OCCLUSION_PREDICTOR, SUPPORTS_ALPHA_RECORDING, PRETRAINED_VISUAL,
    RAW_STATE_KEYS, ALPHA_SCHEMA, actor_keys, observation_dims, observation_state,
    actor_class, parameters, task_name, validate,
)

POLICY_VARIANT = 'vtp_dual_pretrained_spatial'
TASK_METHOD = 'VTP-DualPretrained-Spatial'
AGENT_CONFIG = Path(__file__).parent / 'agents/ppo_dual.yaml'
SPATIAL_TACTILE = 'dual'


def task_parameters(objects):
    return parameters(objects, POLICY_VARIANT)


def task_id(spec):
    return task_name(spec, TASK_METHOD)


def register_task(spec):
    from .registration import register_task as register
    register(spec)
