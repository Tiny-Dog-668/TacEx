"""Simulator-independent contract for the GelFusion-style comparison."""

from pathlib import Path

POLICY_VARIANT = "gelfusion"
ACTOR_CLASS_NAME = "GelFusionActor"
VISION_KEY = "vision_history"
DYNAMIC_KEY = "tactile_dynamic_stats"
WINDOW = 2
FEATURE_DIM = 256
DIFF_THRESHOLD = 0.05
REQUIRES_OCCLUSION_PREDICTOR = False
RAW_STATE_KEYS = (DYNAMIC_KEY,)
AGENT_CONFIG = Path(__file__).parent / "agents" / "ppo.yaml"


def validate(modality, reward_version):
    if modality != "VTP" or reward_version != 4:
        raise ValueError("GelFusion requires four-sensor VTP and the v3 paper environment protocol")


def task_parameters(objects):
    return [dict(object_name=obj, modality="VTP", vision=vision, reward_version=4,
                 policy_variant=POLICY_VARIANT)
            for obj in objects for vision in ("Full", "Downsample32")]


def task_id(spec):
    validate(spec.modality, spec.reward_version)
    return f"TacEx-Paper-GelFusion-{spec.vision}-Drawer-Occlusion-{spec.object_name}-v3"


def actor_keys(tactile_keys):
    return (VISION_KEY, *tactile_keys, DYNAMIC_KEY, "proprio_obs")


def observation_dims(critic_dims, tactile_keys):
    return {VISION_KEY: WINDOW * FEATURE_DIM,
            **{key: WINDOW * FEATURE_DIM for key in tactile_keys},
            DYNAMIC_KEY: 8, "proprio_obs": 18, **critic_dims}


def actor_class():
    from .actor import GelFusionActor
    return GelFusionActor


def observation_state(num_envs, device):
    from .observations import GelFusionObservations
    return GelFusionObservations(num_envs, device)


def register_task(spec):
    from .registration import register_task as register
    register(spec)
