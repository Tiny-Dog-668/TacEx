"""Simulator-independent contract for the grouped tactile gate experiment."""

from pathlib import Path

POLICY_VARIANT = "grouped_tactile_gate"
ACTOR_CLASS_NAME = "GroupedTactileGateActor"
VISION_KEY = "third_resnet"
CONTACT_KEY = "tactile_contact_ratio"
LABEL_KEY = "aux_occlusion_gt"
FEATURE_DIM = 256
NUM_HEADS = 4
ACTOR_INPUT_DIM = 1298
GROUPS = {"down": ("left_down", "right_down"), "inner": ("left", "right")}
INPUT_ORDER = "vision,left_down,right_down,left,right,proprio"
INDENTATION_THRESHOLD_MM = 0.05
CONTACT_AREA_THRESHOLD = 0.01
CONTACT_DEFINITION = "area=mean(clip(surface_mm-depth_mm,0,gel_mm)>0.05mm);group=any(sensor_area>=0.01);not_target_specific"
FUSION_EQUATION = "Tg=flatten(Xg+MHA_g(Xg,Xg,Xg));alpha=sigmoid(MLP(occlusion_pred,P,areas));concat(V,c_down*alpha*T_down,c_inner*(1-alpha)*T_inner,P);no_renormalization"
REQUIRES_OCCLUSION_PREDICTOR = True
RAW_STATE_KEYS = (CONTACT_KEY, LABEL_KEY)
# Generic record_alpha assigns different meanings to alpha and 1-alpha.
SUPPORTS_ALPHA_RECORDING = False
AGENT_CONFIG = Path(__file__).parent / "agents" / "ppo.yaml"


def validate(modality, reward_version):
    if modality != "VTP" or reward_version != 4:
        raise ValueError("Grouped tactile gating requires VTP and the v3 paper environment protocol")


def task_parameters(objects):
    return [dict(object_name=obj, modality="VTP", vision="Downsample32",
                 reward_version=4, policy_variant=POLICY_VARIANT)
            for obj in objects]


def task_id(spec):
    validate(spec.modality, spec.reward_version)
    if spec.object_name not in ("Cube", "Cuboid", "Cylinder") or spec.vision != "Downsample32":
        raise ValueError("GroupedTactileGate requires Cube, Cuboid or Cylinder with Downsample32")
    return f"TacEx-Paper-GroupedTactileGate-Downsample32-Drawer-Occlusion-{spec.object_name}-v3"


def actor_keys(tactile_keys):
    return (VISION_KEY, *tactile_keys, CONTACT_KEY, "proprio_obs")


def observation_dims(critic_dims, tactile_keys):
    return {VISION_KEY: FEATURE_DIM, **{key: FEATURE_DIM for key in tactile_keys},
            "proprio_obs": 18, CONTACT_KEY: 4, LABEL_KEY: 1, **critic_dims}


def actor_class():
    from .actor import GroupedTactileGateActor
    return GroupedTactileGateActor


def observation_state(num_envs, device):
    from .observations import GroupedTactileObservations
    return GroupedTactileObservations(num_envs, device)


def observation_extras(env):
    from ..reliability_gate.observations import depth_measurements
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
