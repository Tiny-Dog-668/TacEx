"""Serializable task identity; retain shared physics, reward and action defaults."""

import gymnasium as gym
from isaaclab.utils import configclass

from ...scene import PaperGraspCfg
from .config import POLICY_VARIANT


def register_task(spec):
    name = f"PaperVTPNoAlpha{spec.object_name}Downsample32Wide150Cfg"
    cfg = configclass(type(name, (PaperGraspCfg,), {
        "__module__": __name__, "task_id": spec.task_id, "object_name": spec.object_name,
        "modality": spec.modality, "vision_profile": spec.vision,
        "reward_version": spec.reward_version, "policy_variant": POLICY_VARIANT,
        "vtp_noalpha_fusion": "T + Tcross; weights 1,1; no renormalization",
        "vtp_noalpha_history_frames": 10,
    }))
    globals()[name] = cfg
    package = __package__.split(".methods.")[0]
    gym.register(id=spec.task_id, entry_point=f"{package}.env:PaperGraspEnv", disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": cfg,
                         "skrl_cfg_entry_point": f"{__package__}.agents:ppo.yaml"})
