"""Simulator-independent specification for VTP with visual position supervision."""

from pathlib import Path
from .memory_profiles import configure_memory_profile

POLICY_VARIANT = "vtp_visual_pos_aux"
ACTOR_CLASS_NAME = "VTPVisualPosAuxActor"
ACTOR_INPUT_DIM = 274
FUSION_EQUATION = "concat(alpha*T+(1-alpha)*Tcross,P)"
TASK_METHOD = "VTP-VisualPosAux"
USES_BASELINE_OBSERVATIONS = False
REQUIRES_OCCLUSION_PREDICTOR = True
SUPPORTS_ALPHA_RECORDING = True
TRAINABLE_VISUAL = True
RAW_STATE_KEYS = ("third_rgb32", "aux_object_xy", "aux_occlusion_gt", "tactile_contact_ratio")
AGENT_CONFIG = Path(__file__).parent / "agents/ppo_vtp_throughput.yaml"
ALPHA_SCHEMA = {"alpha": "tactile-only weight; cross-modal weight=1-alpha",
                "equation": FUSION_EQUATION}


def validate(modality, reward_version):
    if modality != "VTP" or reward_version != 4:
        raise ValueError("VisualPosAux requires VTP and the wide/150-step v3 task")


def parameters(objects, variant):
    return [dict(object_name=obj, modality="VTP", vision="Downsample32", reward_version=4,
                 policy_variant=variant) for obj in objects]


def task_parameters(objects):
    return parameters(objects, POLICY_VARIANT)


def task_name(spec, method):
    validate(spec.modality, spec.reward_version)
    if spec.object_name not in ("Cube", "Cuboid", "Cylinder") or spec.vision != "Downsample32":
        raise ValueError("VisualPosAux supports the three registered objects with Downsample32")
    return f"TacEx-Paper-{method}-Downsample32-Drawer-Occlusion-{spec.object_name}-v3"


def task_id(spec):
    return task_name(spec, TASK_METHOD)


def actor_keys(tactile_keys):
    # The XY teacher is deliberately excluded from the action-input whitelist.
    return ("third_rgb32", *tactile_keys, "tactile_contact_ratio", "proprio_obs")


def observation_dims(critic_dims, tactile_keys):
    # RGB is float32 CHW, 32x32; XY is current env-local world-axis position (m).
    return {"third_rgb32": 3*32*32, **{k: 10*256 for k in tactile_keys},
            "tactile_contact_ratio": 4, "proprio_obs": 18,
            "aux_occlusion_gt": 1, "aux_object_xy": 2, **critic_dims}


def observation_state(num_envs, device):
    from .observations import VisualPositionObservations
    return VisualPositionObservations(num_envs, device)


def encode_features(encoders, rgb, tactile, vision_profile):
    from .observations import encode_inputs
    return encode_inputs(encoders, rgb, tactile, vision_profile)


def observation_extras(env):
    # Reuses the same images/baseline calculation as original VTP, without
    # inserting another render or advancing the tactile-history control step.
    _, ratios = env._touch()
    return {"contact_ratios": ratios}


def supervision(env):
    from .observations import position_labels
    return {"aux_object_xy": position_labels(env)}


def initialize_actor(actor, encoders):
    actor.initialize_visual_encoder(encoders)


def state_preprocessor_class():
    from .optimization import VisualPositionScaler
    return VisualPositionScaler


def agent_class():
    from .optimization import VisualPositionPPO
    return VisualPositionPPO


def actor_class():
    from .actor import VTPVisualPosAuxActor
    return VTPVisualPosAuxActor


def register_task(spec):
    from .registration import register_task as register
    register(spec)


def validate_observations(env, obs):
    import torch
    images = obs["third_rgb32"]
    if images.shape != (env.num_envs, 3072) or not torch.isfinite(images).all():
        raise ValueError("Invalid VisualPosAux image observation")
    if (images < 0).any() or (images > 1).any():
        raise ValueError("VisualPosAux pixels must be unstandardized [0,1]")
    if env.cfg.evaluation and torch.count_nonzero(obs["aux_object_xy"]):
        raise ValueError("Evaluation must not expose true XY auxiliary labels")
