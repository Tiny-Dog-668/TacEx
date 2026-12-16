"""Oracle observations; no changes to the physical task or PPO objective."""

from pathlib import Path

POLICY_VARIANT = "privileged_state"
ACTOR_CLASS_NAME = "PrivilegedStateActor"
ACTOR_INPUT_DIM = 41
PRIVILEGED_ACTOR = True
USES_IMAGE_FEATURES = False
REQUIRES_OCCLUSION_PREDICTOR = False
RAW_STATE_KEYS = ()
AGENT_CONFIG = Path(__file__).parent / "agents" / "ppo.yaml"
# Relative position is object center minus IK TCP, in world-aligned axes.
# Quaternions (wxyz) and velocities use the existing world-axis convention;
# robot root orientation is identical across lanes. Hand state is panda_hand,
# not the offset TCP. Absolute positions are excluded to avoid lane origins.
INPUT_KEYS = (
    "proprio_obs", "critic_target_pos", "critic_can_quat",
    "critic_can_lin_vel", "critic_can_ang_vel", "critic_gripper_quat",
    "critic_gripper_lin_vel", "critic_gripper_ang_vel",
)
INPUT_DIMS = (18, 3, 4, 3, 3, 4, 3, 3)


def validate(modality, reward_version):
    if modality != "P" or reward_version != 4:
        raise ValueError("PrivilegedState requires P and the v3 paper task protocol")


def task_parameters(objects):
    return [dict(object_name=obj, modality="P", vision="Full", reward_version=4,
                 policy_variant=POLICY_VARIANT) for obj in objects]


def task_id(spec):
    validate(spec.modality, spec.reward_version)
    if spec.object_name not in ("Cube", "Cuboid", "Cylinder") or spec.vision != "Full":
        raise ValueError("PrivilegedState requires a registered object and the state-only Full profile")
    return f"TacEx-Paper-PrivilegedState-Drawer-Occlusion-{spec.object_name}-v3"


def actor_keys(tactile_keys):
    return INPUT_KEYS


def observation_dims(critic_dims, tactile_keys):
    return {"proprio_obs": 18, **critic_dims}


def actor_class():
    from .actor import PrivilegedStateActor
    return PrivilegedStateActor


def register_task(spec):
    from .registration import register_task as register
    register(spec)
