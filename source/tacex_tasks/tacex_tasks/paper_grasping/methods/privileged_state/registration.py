"""Independent state-only task; inherit all physical/reward/control defaults."""

import gymnasium as gym
from isaaclab.utils import configclass

from ...scene import PaperGraspCfg
from .config import POLICY_VARIANT, INPUT_KEYS, ACTOR_INPUT_DIM


def register_task(spec):
    name = f"PaperPrivilegedState{spec.object_name}Wide150Cfg"
    cfg = configclass(type(name, (PaperGraspCfg,), {
        "__module__": __name__, "task_id": spec.task_id, "object_name": spec.object_name,
        "modality": spec.modality, "vision_profile": spec.vision,
        "reward_version": spec.reward_version, "policy_variant": POLICY_VARIANT,
        "privileged_state_input_keys": INPUT_KEYS,
        "privileged_state_actor_input_dim": ACTOR_INPUT_DIM,
        "privileged_state_role": "empirical control reference; not a proven upper bound",
    }))
    globals()[name] = cfg
    package = __package__.split(".methods.")[0]
    gym.register(id=spec.task_id, entry_point=f"{package}.env:PaperGraspEnv", disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": cfg,
                         "skrl_cfg_entry_point": f"{__package__}.agents:ppo.yaml"})
