"""Simulator-independent contract for the three-frame hard-gated method."""

from pathlib import Path

POLICY_VARIANT = "visuotactile_rl"
ACTOR_CLASS_NAME = "VisuotactileRLActor"
VISION_KEY = "vision_history"
GATE_KEY = "tactile_gate"
WINDOW = 3
FEATURE_DIM = 256
INDENTATION_THRESHOLD_MM = 0.05
CONTACT_AREA_THRESHOLD = 0.01
GATE_DEFINITION = "any_sensor(mean(clip(surface_mm-depth_mm,0,gel_mm)>threshold_mm)>=area_threshold)"
REQUIRES_OCCLUSION_PREDICTOR = False
RAW_STATE_KEYS = (GATE_KEY,)
AGENT_CONFIG = Path(__file__).parent / "agents" / "ppo.yaml"


def validate(modality, reward_version):
    if modality != "VTP" or reward_version != 4:
        raise ValueError("Visuotactile-RL requires VTP and the v3 paper environment protocol")


def task_parameters(objects):
    return [dict(object_name=obj, modality="VTP", vision=vision, reward_version=4,
                 policy_variant=POLICY_VARIANT)
            for obj in objects for vision in ("Full", "Downsample32")]


def task_id(spec):
    validate(spec.modality, spec.reward_version)
    return f"TacEx-Paper-VisuotactileRL-{spec.vision}-Drawer-Occlusion-{spec.object_name}-v3"


def actor_keys(tactile_keys):
    return (VISION_KEY, *tactile_keys, GATE_KEY, "proprio_obs")


def observation_dims(critic_dims, tactile_keys):
    return {VISION_KEY: WINDOW * FEATURE_DIM,
            **{key: WINDOW * FEATURE_DIM for key in tactile_keys},
            GATE_KEY: 1, "proprio_obs": 18, **critic_dims}


def actor_class():
    from .actor import VisuotactileRLActor
    return VisuotactileRLActor


def observation_state(num_envs, device):
    from .observations import VisuotactileRLObservations
    return VisuotactileRLObservations(num_envs, device)


def observation_extras(env):
    from .observations import depth_inputs
    return depth_inputs(env)


def validate_observations(env, obs):
    from .observations import contact_gate
    import torch
    expected, _ = contact_gate(**observation_extras(env))
    torch.testing.assert_close(obs[GATE_KEY], expected, rtol=0, atol=0)
    assert ((obs[GATE_KEY] == 0) | (obs[GATE_KEY] == 1)).all()


def register_task(spec):
    from .registration import register_task as register
    register(spec)
