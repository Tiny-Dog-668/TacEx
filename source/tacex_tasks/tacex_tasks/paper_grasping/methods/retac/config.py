"""Simulator-independent contract for ReTac-ACT fusion, not full ACT training."""

from pathlib import Path

POLICY_VARIANT = "retac"
ACTOR_CLASS_NAME = "ReTacActor"
VISION_KEY = "vision_spatial"
VISION_TOKENS = 49
FEATURE_DIM = 256
EMBED_DIM = 512
NUM_HEADS = 8
GATE_HIDDEN_DIMS = (128, 64)  # Adaptation choice; paper specifies three layers, not widths.
GATE_EQUATION = "alpha=sigmoid(MLP3(proprio18)/clamp_min(tau_g,0.1));tau_g_init=1"
FUSION_EQUATION = "Vtilde=LN(V+MHA(V,T,T));Ttilde=LN(T+MHA(T,V,V));Vstar=(1-alpha)*V+alpha*Vtilde;Tstar=alpha*T+(1-alpha)*Ttilde"
ADAPTATION = "equations_1_to_3_only;frozen_single_view_49x256;four_touch_256;512_dim_8_heads;mean_pool_each_branch;PPO;no_ACT_CVAE_TacRecon_InfoNCE"
REQUIRES_OCCLUSION_PREDICTOR = False
RAW_STATE_KEYS = ()
# Generic record_alpha assumes direct modality weighting/contact/occlusion.
# Reciprocal fusion retains both original modalities even at alpha endpoints.
SUPPORTS_ALPHA_RECORDING = False
AGENT_CONFIG = Path(__file__).parent / "agents" / "ppo.yaml"


def validate(modality, reward_version):
    if modality != "VTP" or reward_version != 4:
        raise ValueError("ReTac fusion requires VTP and the v3 paper environment protocol")


def task_parameters(objects):
    return [dict(object_name=obj, modality="VTP", vision=vision, reward_version=4,
                 policy_variant=POLICY_VARIANT)
            for obj in objects for vision in ("Full", "Downsample32")]


def task_id(spec):
    validate(spec.modality, spec.reward_version)
    return f"TacEx-Paper-ReTac-{spec.vision}-Drawer-Occlusion-{spec.object_name}-v3"


def actor_keys(tactile_keys):
    return (VISION_KEY, *tactile_keys, "proprio_obs")


def observation_dims(critic_dims, tactile_keys):
    return {VISION_KEY: VISION_TOKENS * FEATURE_DIM,
            **{key: FEATURE_DIM for key in tactile_keys}, "proprio_obs": 18, **critic_dims}


def actor_class():
    from .actor import ReTacActor
    return ReTacActor


def encode_features(encoders, rgb, tactile, vision_profile):
    return encoders.forward_spatial(rgb, tactile, vision_profile)


def observation_state(num_envs, device):
    from .observations import ReTacObservations
    return ReTacObservations(num_envs, device)


def validate_observations(env, obs):
    assert obs[VISION_KEY].shape == (env.num_envs, VISION_TOKENS * FEATURE_DIM)


def register_task(spec):
    from .registration import register_task as register
    register(spec)
