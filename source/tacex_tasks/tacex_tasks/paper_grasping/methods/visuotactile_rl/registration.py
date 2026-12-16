"""Lazy Isaac registration with stable, pickle-compatible configuration names."""

import gymnasium as gym
from isaaclab.utils import configclass

from ...scene import PaperGraspCfg
from .config import (WINDOW, INDENTATION_THRESHOLD_MM,
                     CONTACT_AREA_THRESHOLD, GATE_DEFINITION)


def register_task(spec):
    name = f"PaperVisuotactileRL{spec.object_name}{spec.vision}Wide150Cfg"
    _register(spec, name, "ppo.yaml")


def register_nogate_task(spec):
    _register(spec, f"PaperVisuotactileRLNoGate{spec.object_name}Downsample32Wide150Cfg", "ppo_nogate.yaml",
              visuotactile_contact_gate_enabled=False)


def _register(spec, name, agent_config, **fields):
    cfg = configclass(type(name, (PaperGraspCfg,), {
        "__module__": __name__, "task_id": spec.task_id, "object_name": spec.object_name,
        "modality": spec.modality, "vision_profile": spec.vision,
        "reward_version": spec.reward_version, "policy_variant": spec.policy_variant,
        "visuotactile_indentation_threshold_mm": INDENTATION_THRESHOLD_MM,
        "visuotactile_contact_area_threshold": CONTACT_AREA_THRESHOLD,
        "visuotactile_gate_definition": GATE_DEFINITION,
        "visuotactile_history_frames": WINDOW, "visuotactile_history_order": "oldest_to_newest",
        **fields,
    }))
    globals()[name] = cfg
    package = __package__.split(".methods.")[0]
    gym.register(id=spec.task_id, entry_point=f"{package}.env:PaperGraspEnv", disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": cfg,
                         "skrl_cfg_entry_point": f"{__package__}.agents:{agent_config}"})
