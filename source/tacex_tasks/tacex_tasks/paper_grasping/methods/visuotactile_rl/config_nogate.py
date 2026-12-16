"""Per-object Downsample32 ablation with an always-open tactile path."""

from . import config as gated
from .config import (
    RAW_STATE_KEYS, REQUIRES_OCCLUSION_PREDICTOR, actor_keys,
    observation_dims, observation_extras, observation_state, validate, validate_observations,
)

POLICY_VARIANT = "visuotactile_rl_nogate"
ACTOR_CLASS_NAME = "VisuotactileRLNoGateActor"
AGENT_CONFIG = gated.AGENT_CONFIG.with_name("ppo_nogate.yaml")


def task_parameters(objects):
    return [dict(object_name=obj, modality="VTP", vision="Downsample32",
                 reward_version=4, policy_variant=POLICY_VARIANT)
            for obj in objects]


def task_id(spec):
    validate(spec.modality, spec.reward_version)
    if spec.object_name not in ("Cube", "Cuboid", "Cylinder") or spec.vision != "Downsample32":
        raise ValueError("VisuotactileRL-NoGate requires Cube, Cuboid or Cylinder with Downsample32")
    return gated.task_id(spec).replace("-VisuotactileRL-", "-VisuotactileRL-NoGate-")


def actor_class():
    from .actor import VisuotactileRLNoGateActor
    return VisuotactileRLNoGateActor


def register_task(spec):
    from .registration import register_nogate_task
    register_nogate_task(spec)
