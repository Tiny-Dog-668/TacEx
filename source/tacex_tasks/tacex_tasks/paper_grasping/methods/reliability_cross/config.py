"""Pure contract for reliability-gated tactile-Q / 49-visual-KV attention."""

from pathlib import Path

from ..reliability_gate.config import (
    VISION_KEY, SPATIAL_KEY, CONTACT_KEY, LABEL_KEY, WINDOW, FEATURE_DIM, VISION_TOKENS,
    INDENTATION_THRESHOLD_MM, CONTACT_AREA_THRESHOLD, GATE_EQUATION, CONTACT_DEFINITION,
    REQUIRES_OCCLUSION_PREDICTOR, SUPPORTS_ALPHA_RECORDING, RAW_STATE_KEYS,
    validate, parameters, observation_extras, validate_observations as validate_common,
    actor_keys as common_keys, observation_dims as common_dims,
)

POLICY_VARIANT = "reliability_cross"
ACTOR_CLASS_NAME = "ReliabilityCrossActor"
AGENT_CONFIG = Path(__file__).parent / "agents" / "ppo.yaml"
FUSION_EQUATION = "U=Q+(1-alpha)*MHA(Q,K49,V49); Tcross=project(U+FFN(LN(U))); concat((1-alpha)*V,alpha*Tcross,P)"
ALPHA_SCHEMA = dict(
    alpha="coefficient of the tactile residual/visual-enhanced branch; cross_weight is visual injection and direct visual coefficient 1-alpha",
    equation=FUSION_EQUATION,
    contact="measured depth indentation area ratios, left/right/left_down/right_down; not target-specific")


def task_parameters(objects):
    return parameters(objects, POLICY_VARIANT)


def task_id(spec):
    validate(spec.modality, spec.reward_version)
    return f"TacEx-Paper-ReliabilityCross-{spec.vision}-Drawer-Occlusion-{spec.object_name}-v3"


def actor_keys(tactile_keys):
    return (*common_keys(tactile_keys), SPATIAL_KEY)


def observation_dims(critic_dims, tactile_keys):
    return {**common_dims(critic_dims, tactile_keys), SPATIAL_KEY: VISION_TOKENS * FEATURE_DIM}


def actor_class():
    from .actor import ReliabilityCrossActor
    return ReliabilityCrossActor


def encode_features(encoders, rgb, tactile, vision_profile):
    return encoders.forward_spatial(rgb, tactile, vision_profile)


def observation_state(num_envs, device):
    from ..reliability_gate.observations import ReliabilityObservations
    return ReliabilityObservations(num_envs, device, spatial=True)


def validate_observations(env, obs):
    validate_common(env, obs)
    assert obs[SPATIAL_KEY].shape == (env.num_envs, VISION_TOKENS * FEATURE_DIM)


def register_task(spec):
    from .registration import register_task as register
    register(spec)
