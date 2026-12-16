"""No-alpha ablation; retain original ten-frame observations and PPO loss."""

from pathlib import Path

POLICY_VARIANT = "vtp_noalpha"
ACTOR_CLASS_NAME = "VTPNoAlphaActor"
ACTOR_INPUT_DIM = 274
USES_BASELINE_OBSERVATIONS = True
REQUIRES_OCCLUSION_PREDICTOR = True
SUPPORTS_ALPHA_RECORDING = False
RAW_STATE_KEYS = ("aux_occlusion_gt", "tactile_contact_ratio")
AGENT_CONFIG = Path(__file__).parent / "agents" / "ppo.yaml"


def validate(modality, reward_version):
    if modality != "VTP" or reward_version != 4:
        raise ValueError("VTP-NoAlpha requires VTP and the v3 paper protocol")


def task_parameters(objects):
    return [dict(object_name=obj, modality="VTP", vision="Downsample32", reward_version=4,
                 policy_variant=POLICY_VARIANT) for obj in objects]


def task_id(spec):
    validate(spec.modality, spec.reward_version)
    if spec.object_name not in ("Cube", "Cuboid", "Cylinder") or spec.vision != "Downsample32":
        raise ValueError("VTP-NoAlpha requires Cube, Cuboid or Cylinder with Downsample32")
    return f"TacEx-Paper-VTP-NoAlpha-Downsample32-Drawer-Occlusion-{spec.object_name}-v3"


def actor_keys(tactile_keys):
    return ("third_resnet", *tactile_keys, "proprio_obs")


def observation_dims(critic_dims, tactile_keys):
    return {"third_resnet": 256, **{key: 2560 for key in tactile_keys},
            "tactile_contact_ratio": 4, "aux_occlusion_gt": 1,
            "proprio_obs": 18, **critic_dims}


def observation_state(num_envs, device):
    from ...state import TactileHistory
    return TactileHistory(num_envs, device, window=10)


def actor_class():
    from .actor import VTPNoAlphaActor
    return VTPNoAlphaActor


def register_task(spec):
    from .registration import register_task as register
    register(spec)
