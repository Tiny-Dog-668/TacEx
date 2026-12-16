"""Pure contract for the VTT-style spatial fusion comparison."""

from pathlib import Path

POLICY_VARIANT = "vtt"
ACTOR_CLASS_NAME = "VTTActor"
VISION_KEY = "vision_spatial"
CONTACT_KEY = "aux_contact_gt"
TIME_KEY = "aux_pair_time"
VISION_TOKENS = 49
FEATURE_DIM = 256
TOKEN_COUNT = 55
TIME_MODULUS = 65536
PAIR_TOLERANCE = 1e-6
INDENTATION_THRESHOLD_MM = 0.05
CONTACT_AREA_THRESHOLD = 0.01
CONTACT_DEFINITION = "any_sensor(mean(clip(surface_mm-depth_mm,0,gel_mm)>0.05)>=0.01)"
SOURCE_COMMIT = "256677fc6b150fd2e01eed95570f3fc50778600e"
TOKEN_ORDER = "alignment,contact,vision_row_major_7x7,left,right,left_down,right_down"
REQUIRES_OCCLUSION_PREDICTOR = False
RAW_STATE_KEYS = (CONTACT_KEY, TIME_KEY)
AGENT_CONFIG = Path(__file__).parent / "agents" / "ppo.yaml"


def validate(modality, reward_version):
    if modality != "VTP" or reward_version != 4:
        raise ValueError("VTT requires VTP and the v3 paper environment protocol")


def task_parameters(objects):
    return [dict(object_name=obj, modality="VTP", vision=vision, reward_version=4,
                 policy_variant=POLICY_VARIANT)
            for obj in objects for vision in ("Full", "Downsample32")]


def task_id(spec):
    validate(spec.modality, spec.reward_version)
    return f"TacEx-Paper-VTT-{spec.vision}-Drawer-Occlusion-{spec.object_name}-v3"


def actor_keys(tactile_keys):
    return (VISION_KEY, *tactile_keys, "proprio_obs")


def observation_dims(critic_dims, tactile_keys):
    return {VISION_KEY: VISION_TOKENS * FEATURE_DIM,
            **{key: FEATURE_DIM for key in tactile_keys}, "proprio_obs": 18,
            **critic_dims, CONTACT_KEY: 1, TIME_KEY: 1}


def actor_class():
    from .actor import VTTActor
    return VTTActor


def encode_features(encoders, rgb, tactile, vision_profile):
    return encoders.forward_spatial(rgb, tactile, vision_profile)


def observation_state(num_envs, device):
    from .observations import VTTObservations
    return VTTObservations(num_envs, device)


def observation_extras(env):
    from .observations import measured_contact
    return {"contact": measured_contact(env)}


def validate_observations(env, obs):
    import torch
    from .observations import measured_contact
    torch.testing.assert_close(obs[CONTACT_KEY], measured_contact(env), rtol=0, atol=0)
    assert obs[VISION_KEY].shape == (env.num_envs, VISION_TOKENS * FEATURE_DIM)
    assert ((obs[CONTACT_KEY] == 0) | (obs[CONTACT_KEY] == 1)).all()
    assert (obs[TIME_KEY] == int(env.common_step_counter) % TIME_MODULUS).all()


def register_task(spec):
    from .registration import register_task as register
    register(spec)
