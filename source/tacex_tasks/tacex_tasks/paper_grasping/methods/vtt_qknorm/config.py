"""VTT observation contract and separate per-object Downsample32 task identities."""

from pathlib import Path

from ..vtt.config import (
    RAW_STATE_KEYS, REQUIRES_OCCLUSION_PREDICTOR, actor_keys, encode_features,
    observation_dims, observation_extras, observation_state, validate, validate_observations,
)

POLICY_VARIANT = "vtt_qknorm"
ACTOR_CLASS_NAME = "VTTQKNormActor"
QK_SCALE = 2.0
QK_EPSILON = 1e-6
AGENT_CONFIG = Path(__file__).parent / "agents" / "ppo.yaml"


def task_parameters(objects):
    return [dict(object_name=obj, modality="VTP", vision="Downsample32", reward_version=4,
                 policy_variant=POLICY_VARIANT) for obj in objects]


def task_id(spec):
    validate(spec.modality, spec.reward_version)
    if spec.object_name not in ("Cube", "Cuboid", "Cylinder") or spec.vision != "Downsample32":
        raise ValueError("VTT-QKNorm requires Cube, Cuboid or Cylinder with Downsample32")
    return f"TacEx-Paper-VTT-QKNorm-Downsample32-Drawer-Occlusion-{spec.object_name}-v3"


def actor_class():
    from .actor import VTTQKNormActor
    return VTTQKNormActor


def register_task(spec):
    from .registration import register_task as register
    register(spec)
