"""Lazy task registration with serializable method-specific environment configs."""

import gymnasium as gym
from isaaclab.utils import configclass

from ...scene import PaperGraspCfg
from .config import POLICY_VARIANT, GATE_EQUATION, FUSION_EQUATION, ADAPTATION, GATE_HIDDEN_DIMS


def register_task(spec):
    name = f"PaperReTac{spec.object_name}{spec.vision}Wide150Cfg"
    cfg = configclass(type(name, (PaperGraspCfg,), {
        "__module__": __name__, "task_id": spec.task_id, "object_name": spec.object_name,
        "modality": spec.modality, "vision_profile": spec.vision,
        "reward_version": spec.reward_version, "policy_variant": POLICY_VARIANT,
        "retac_gate_equation": GATE_EQUATION, "retac_fusion_equation": FUSION_EQUATION,
        "retac_adaptation": ADAPTATION, "retac_gate_hidden_dims": GATE_HIDDEN_DIMS,
        "retac_reference": "Ruan et al., ReTac-ACT (2026), Sec. III-C, equations (1)-(3)",
    }))
    globals()[name] = cfg
    package = __package__.split(".methods.")[0]
    gym.register(id=spec.task_id, entry_point=f"{package}.env:PaperGraspEnv", disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": cfg, "skrl_cfg_entry_point": f"{__package__}.agents:ppo.yaml"})
