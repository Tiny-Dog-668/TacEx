"""Two-frame GelFusion contract; only the attention score equation changes."""

from pathlib import Path

from ..gelfusion.config import (
    VISION_KEY, DYNAMIC_KEY, WINDOW, FEATURE_DIM, DIFF_THRESHOLD,
    REQUIRES_OCCLUSION_PREDICTOR, RAW_STATE_KEYS,
    validate, actor_keys, observation_dims, observation_state,
)

POLICY_VARIANT = "gelfusion_qknorm"
ACTOR_CLASS_NAME = "GelFusionQKNormActor"
QK_SCALE = 2.0
QK_EPSILON = 1e-6
AGENT_CONFIG = Path(__file__).parent / "agents" / "ppo.yaml"


def task_parameters(objects):
    return [dict(object_name=obj, modality="VTP", vision=vision, reward_version=4,
                 policy_variant=POLICY_VARIANT)
            for obj in objects for vision in ("Full", "Downsample32")]


def task_id(spec):
    validate(spec.modality, spec.reward_version)
    return f"TacEx-Paper-GelFusion-QKNorm-{spec.vision}-Drawer-Occlusion-{spec.object_name}-v3"


def actor_class():
    from .actor import GelFusionQKNormActor
    return GelFusionQKNormActor


def register_task(spec):
    from .registration import register_task as register
    register(spec)
