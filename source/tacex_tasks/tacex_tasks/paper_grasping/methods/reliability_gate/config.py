"""Pure contract shared by the two reliability-gated experiments."""

from pathlib import Path

POLICY_VARIANT = "reliability_gate"
ACTOR_CLASS_NAME = "ReliabilityGateActor"
VISION_KEY = "third_resnet"
SPATIAL_KEY = "vision_spatial"
CONTACT_KEY = "tactile_contact_ratio"
LABEL_KEY = "aux_occlusion_gt"
WINDOW = 10
FEATURE_DIM = 256
VISION_TOKENS = 49
INDENTATION_THRESHOLD_MM = 0.05
CONTACT_AREA_THRESHOLD = 0.01
REQUIRES_OCCLUSION_PREDICTOR = True
SUPPORTS_ALPHA_RECORDING = True
RAW_STATE_KEYS = (CONTACT_KEY, LABEL_KEY)
GATE_EQUATION = "ct=any_depth_contact*sigmoid(MLP(T,P,areas)); alpha=ct*sigmoid(b+softplus(k)*occlusion_pred)"
FUSION_EQUATION = "concat((1-alpha)*V,alpha*T,P)"
CONTACT_DEFINITION = "areas=mean(clip(surface_mm-depth_mm,0,gel_mm)>0.05); any(areas>=0.01)"
AGENT_CONFIG = Path(__file__).parent / "agents" / "ppo.yaml"
ALPHA_SCHEMA = dict(
    alpha="feature coefficient of the tactile branch; cross_weight is the direct visual coefficient 1-alpha",
    equation=FUSION_EQUATION,
    contact="measured depth indentation area ratios, left/right/left_down/right_down; not target-specific")


def validate(modality, reward_version):
    if modality != "VTP" or reward_version != 4:
        raise ValueError("Reliability methods require four-sensor VTP and the v3 environment protocol")


def parameters(objects, variant):
    return [dict(object_name=obj, modality="VTP", vision=vision, reward_version=4, policy_variant=variant)
            for obj in objects for vision in ("Full", "Downsample32")]


def task_parameters(objects):
    return parameters(objects, POLICY_VARIANT)


def task_id(spec):
    validate(spec.modality, spec.reward_version)
    return f"TacEx-Paper-ReliabilityGate-{spec.vision}-Drawer-Occlusion-{spec.object_name}-v3"


def actor_keys(tactile_keys):
    return (VISION_KEY, *tactile_keys, CONTACT_KEY, "proprio_obs")


def observation_dims(critic_dims, tactile_keys):
    return {VISION_KEY: FEATURE_DIM, **{key: WINDOW * FEATURE_DIM for key in tactile_keys},
            CONTACT_KEY: 4, "proprio_obs": 18, LABEL_KEY: 1, **critic_dims}


def actor_class():
    from .actor import ReliabilityGateActor
    return ReliabilityGateActor


def observation_state(num_envs, device):
    from .observations import ReliabilityObservations
    return ReliabilityObservations(num_envs, device)


def observation_extras(env):
    from .observations import depth_measurements
    return depth_measurements(env)


def validate_observations(env, obs):
    import torch
    from ..visuotactile_rl.observations import contact_gate
    _, ratios = contact_gate(**observation_extras(env))
    torch.testing.assert_close(obs[CONTACT_KEY], ratios, rtol=0, atol=0)
    assert obs[VISION_KEY].shape == (env.num_envs, FEATURE_DIM)


def register_task(spec):
    from .registration import register_task as register
    register(spec)
