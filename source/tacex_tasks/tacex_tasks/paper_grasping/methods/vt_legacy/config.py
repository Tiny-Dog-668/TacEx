"""Simulator-independent contract for the historical plain-VT architecture."""

from pathlib import Path

POLICY_VARIANT = "vt_legacy"
ACTOR_CLASS_NAME = "VTLegacyActor"
VISION_KEY = "third_resnet"
FEATURE_DIM = 256
TACTILE_LATENT_DIM = 256
ACTOR_INPUT_DIM = 530
REQUIRES_OCCLUSION_PREDICTOR = False
RAW_STATE_KEYS = ()
AGENT_CONFIG = Path(__file__).parent / "agents" / "ppo.yaml"
INPUT_ORDER = "vision,tactile_projection(left,right,left_down,right_down),proprio"


def validate(modality, reward_version):
    if modality != "VTP" or reward_version != 4:
        raise ValueError("VTLegacy requires VTP and the v3 paper environment protocol")


def task_parameters(objects):
    return [dict(object_name=obj, modality="VTP", vision=vision, reward_version=4,
                 policy_variant=POLICY_VARIANT)
            for obj in objects for vision in ("Full", "Downsample32")]


def task_id(spec):
    validate(spec.modality, spec.reward_version)
    return f"TacEx-Paper-VTLegacy-{spec.vision}-Drawer-Occlusion-{spec.object_name}-v3"


def actor_keys(tactile_keys):
    return (VISION_KEY, *tactile_keys, "proprio_obs")


def observation_dims(critic_dims, tactile_keys):
    return {VISION_KEY: FEATURE_DIM, **{key: FEATURE_DIM for key in tactile_keys},
            "proprio_obs": 18, **critic_dims}


def actor_class():
    from .actor import VTLegacyActor
    return VTLegacyActor


def observation_state(num_envs, device):
    from .observations import CurrentFrameObservations
    return CurrentFrameObservations(num_envs, device)


def register_task(spec):
    from .registration import register_task as register
    register(spec)
