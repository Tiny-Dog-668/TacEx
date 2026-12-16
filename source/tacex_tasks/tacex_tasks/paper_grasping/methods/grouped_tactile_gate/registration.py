"""Lazy, serializable registration for per-object Downsample32 experiments."""

import gymnasium as gym
from isaaclab.utils import configclass

from ...scene import PaperGraspCfg
from .config import (POLICY_VARIANT, GROUPS, INPUT_ORDER, FUSION_EQUATION,
                     INDENTATION_THRESHOLD_MM, CONTACT_AREA_THRESHOLD, CONTACT_DEFINITION)


def register_task(spec):
    name = f"PaperGroupedTactileGate{spec.object_name}Downsample32Wide150Cfg"
    cfg = configclass(type(name, (PaperGraspCfg,), {
        "__module__": __name__, "task_id": spec.task_id, "object_name": spec.object_name,
        "modality": spec.modality, "vision_profile": spec.vision,
        "reward_version": spec.reward_version, "policy_variant": POLICY_VARIANT,
        "reliability_indentation_threshold_mm": INDENTATION_THRESHOLD_MM,
        "reliability_contact_area_threshold": CONTACT_AREA_THRESHOLD,
        "grouped_tactile_groups": GROUPS, "grouped_tactile_input_order": INPUT_ORDER,
        "grouped_tactile_fusion_equation": FUSION_EQUATION,
        "grouped_tactile_contact_definition": CONTACT_DEFINITION,
        "grouped_tactile_history_frames": 1, "grouped_tactile_gate_hidden_dim": 64,
        "grouped_tactile_num_heads": 4, "grouped_tactile_normalization": "running_standardization_only",
        "grouped_tactile_visual_proxy": "predicted_initial_scene_bbox_occlusion; not dynamic visual reliability",
    }))
    globals()[name] = cfg
    package = __package__.split(".methods.")[0]
    gym.register(id=spec.task_id, entry_point=f"{package}.env:PaperGraspEnv", disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": cfg, "skrl_cfg_entry_point": f"{__package__}.agents:ppo.yaml"})
