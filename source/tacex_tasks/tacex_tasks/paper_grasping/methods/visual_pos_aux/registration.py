"""Six independently named tasks; all original physics/reward defaults retained."""

import gymnasium as gym
from isaaclab.utils import configclass
from ...scene import PaperGraspCfg
from .. import get_method


def register_task(spec):
    method = get_method(spec.policy_variant)
    prefix = method.ACTOR_CLASS_NAME.removesuffix("Actor")
    name = f"Paper{prefix}{spec.object_name}Downsample32Wide150Cfg"
    cfg = configclass(type(name, (PaperGraspCfg,), {
        "__module__": __name__, "task_id": spec.task_id, "object_name": spec.object_name,
        "modality": spec.modality, "vision_profile": spec.vision,
        "reward_version": spec.reward_version, "policy_variant": spec.policy_variant,
        "visual_pos_aux_fusion": method.FUSION_EQUATION,
        "visual_pos_aux_actor_input_dim": method.ACTOR_INPUT_DIM,
        "visual_pos_aux_history_frames": 10,
        "visual_pos_aux_encoder_storage": "checkpoint.policy.vision_encoder",
    }))
    globals()[name] = cfg
    package = __package__.split(".methods.")[0]
    yaml = method.AGENT_CONFIG.name
    gym.register(id=spec.task_id, entry_point=f"{package}.env:PaperGraspEnv", disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": cfg,
                         "skrl_cfg_entry_point": f"{__package__}.agents:{yaml}"})
