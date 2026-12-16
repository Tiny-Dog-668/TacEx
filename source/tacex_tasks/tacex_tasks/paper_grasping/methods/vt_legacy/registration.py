"""Delay Isaac imports; provide stable, pickleable task configuration names."""

import gymnasium as gym
from isaaclab.utils import configclass

from ...scene import PaperGraspCfg
from .config import POLICY_VARIANT, INPUT_ORDER


def register_task(spec):
    name = f"PaperVTLegacy{spec.object_name}{spec.vision}Wide150Cfg"
    cfg = configclass(type(name, (PaperGraspCfg,), {
        "__module__": __name__, "task_id": spec.task_id, "object_name": spec.object_name,
        "modality": spec.modality, "vision_profile": spec.vision,
        "reward_version": spec.reward_version, "policy_variant": POLICY_VARIANT,
        "vt_legacy_input_order": INPUT_ORDER, "vt_legacy_history_frames": 1,
    }))
    globals()[name] = cfg
    package = __package__.split(".methods.")[0]
    gym.register(id=spec.task_id, entry_point=f"{package}.env:PaperGraspEnv", disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": cfg,
                         "skrl_cfg_entry_point": f"{__package__}.agents:ppo.yaml"})
