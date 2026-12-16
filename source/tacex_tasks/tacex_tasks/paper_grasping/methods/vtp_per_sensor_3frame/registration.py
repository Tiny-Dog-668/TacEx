"""One task-isolated experiment, with an importable/pickleable configuration."""

import gymnasium as gym
from isaaclab.utils import configclass

from ...scene import PaperGraspCfg
from ..visuotactile_rl.config import (
    WINDOW, INDENTATION_THRESHOLD_MM, CONTACT_AREA_THRESHOLD, GATE_DEFINITION,
)
from .config import POLICY_VARIANT, INPUT_ORDER, PROJECTION


def register_task(spec):
    name = f"PaperVTPPerSensor3Frame{spec.object_name}Downsample32Wide150Cfg"
    cfg = configclass(type(name, (PaperGraspCfg,), {
        "__module__": __name__, "task_id": spec.task_id, "object_name": spec.object_name,
        "modality": spec.modality, "vision_profile": spec.vision,
        "reward_version": spec.reward_version, "policy_variant": POLICY_VARIANT,
        "visuotactile_indentation_threshold_mm": INDENTATION_THRESHOLD_MM,
        "visuotactile_contact_area_threshold": CONTACT_AREA_THRESHOLD,
        "visuotactile_gate_definition": GATE_DEFINITION,
        "visuotactile_history_frames": WINDOW, "visuotactile_history_order": "oldest_to_newest",
        "visuotactile_contact_gate_enabled": False,
        "vtp_per_sensor_input_order": INPUT_ORDER, "vtp_per_sensor_projection": PROJECTION,
        "vtp_per_sensor_shared_weights": False,
    }))
    globals()[name] = cfg
    package = __package__.split(".methods.")[0]
    gym.register(id=spec.task_id, entry_point=f"{package}.env:PaperGraspEnv", disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": cfg, "skrl_cfg_entry_point": f"{__package__}.agents:ppo.yaml"})
