"""Stable configurations for tactile-Q / spatial-visual-KV reliability fusion."""

import gymnasium as gym
from isaaclab.utils import configclass

from ...scene import PaperGraspCfg
from .config import POLICY_VARIANT, WINDOW, GATE_EQUATION, FUSION_EQUATION, CONTACT_DEFINITION


def register_task(spec):
    name = f"PaperReliabilityCross{spec.object_name}{spec.vision}Wide150Cfg"
    cfg = configclass(type(name, (PaperGraspCfg,), {
        "__module__": __name__, "task_id": spec.task_id, "object_name": spec.object_name,
        "modality": spec.modality, "vision_profile": spec.vision,
        "reward_version": spec.reward_version, "policy_variant": POLICY_VARIANT,
        "reliability_history_frames": WINDOW, "reliability_history_order": "oldest_to_newest",
        "reliability_gate_equation": GATE_EQUATION, "reliability_fusion_equation": FUSION_EQUATION,
        "reliability_contact_definition": CONTACT_DEFINITION,
        "reliability_indentation_threshold_mm": .05, "reliability_contact_area_threshold": .01,
        "reliability_visual_proxy": "predicted_initial_scene_bbox_occlusion; not dynamic visual reliability",
        "reliability_visual_token_order": "row_major_7x7; learned_position_encoding",
        "reliability_sensor_order": "left,right,left_down,right_down; learned_sensor_encoding",
        "reliability_attention": "4_queries,49_keys,256_dim,4_heads,dropout_0",
    }))
    globals()[name] = cfg
    package = __package__.split(".methods.")[0]
    gym.register(id=spec.task_id, entry_point=f"{package}.env:PaperGraspEnv", disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": cfg, "skrl_cfg_entry_point": f"{__package__}.agents:ppo.yaml"})
