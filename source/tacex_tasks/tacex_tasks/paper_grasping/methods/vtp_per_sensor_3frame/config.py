"""Pure contract: NoGate observations, independent per-sensor compression."""

from pathlib import Path

from ..visuotactile_rl.config import (
    VISION_KEY, GATE_KEY, WINDOW, FEATURE_DIM, RAW_STATE_KEYS,
    REQUIRES_OCCLUSION_PREDICTOR, observation_dims, observation_state,
    observation_extras, validate_observations, validate,
)

POLICY_VARIANT = "vtp_per_sensor_3frame"
ACTOR_CLASS_NAME = "VTPPerSensor3FrameActor"
ACTOR_INPUT_DIM = 1298
INPUT_ORDER = "vision,left,right,left_down,right_down,proprio"
PROJECTION = "vision:LN768-Linear768to256-ELU;each_touch:independent_LN768-Linear768to256-ELU"
SUPPORTS_ALPHA_RECORDING = False
AGENT_CONFIG = Path(__file__).parent / "agents" / "ppo.yaml"


def task_parameters(objects):
    return [dict(object_name=obj, modality="VTP", vision="Downsample32",
                 reward_version=4, policy_variant=POLICY_VARIANT)
            for obj in objects]


def task_id(spec):
    validate(spec.modality, spec.reward_version)
    if spec.object_name not in ("Cube", "Cuboid", "Cylinder") or spec.vision != "Downsample32":
        raise ValueError("VTPPerSensor3Frame requires Cube, Cuboid or Cylinder with Downsample32")
    return f"TacEx-Paper-VTPPerSensor3Frame-Downsample32-Drawer-Occlusion-{spec.object_name}-v3"


def actor_keys(tactile_keys):
    # The measured contact flag remains in observations for direct NoGate parity,
    # but is diagnostic-only: neither inference nor a learned gate consumes it.
    return (VISION_KEY, *tactile_keys, "proprio_obs")


def actor_class():
    from .actor import VTPPerSensor3FrameActor
    return VTPPerSensor3FrameActor


def register_task(spec):
    from .registration import register_task as register
    register(spec)
