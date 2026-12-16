"""Cuboid Downsample32 comparison with 256-dimensional token fusion."""

from . import config as qknorm
from .config import (
    RAW_STATE_KEYS, REQUIRES_OCCLUSION_PREDICTOR, actor_keys, encode_features,
    observation_dims, observation_extras, observation_state, validate, validate_observations,
)

POLICY_VARIANT = "vtt_qknorm_dim256"
ACTOR_CLASS_NAME = "VTTQKNormDim256Actor"
AGENT_CONFIG = qknorm.AGENT_CONFIG.with_name("ppo_dim256.yaml")


def task_parameters(objects):
    return [dict(parameters, policy_variant=POLICY_VARIANT)
            for parameters in qknorm.task_parameters(objects)]


def task_id(spec):
    return qknorm.task_id(spec).replace("-QKNorm-", "-QKNorm-Dim256-")


def actor_class():
    from .actor import VTTQKNormDim256Actor
    return VTTQKNormDim256Actor


def register_task(spec):
    from .registration import register_dim256_task
    register_dim256_task(spec)
