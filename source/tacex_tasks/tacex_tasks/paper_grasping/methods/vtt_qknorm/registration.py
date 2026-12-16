"""Register the task with a separate configuration class and checkpoint identity."""

import gymnasium as gym
from isaaclab.utils import configclass

from ...scene import PaperGraspCfg
from ..vtt.registration import config_fields
from .config import QK_EPSILON, QK_SCALE


def register_task(spec):
    _register(spec, f"PaperVTTQKNorm{spec.object_name}Downsample32Wide150Cfg", "ppo.yaml")


def register_dim256_task(spec):
    _register(spec, f"PaperVTTQKNormDim256{spec.object_name}Downsample32Wide150Cfg", "ppo_dim256.yaml",
              vtt_embed_dim=256)


def _register(spec, name, agent_config, **fields):
    cfg = configclass(type(name, (PaperGraspCfg,), {
        "__module__": __name__, **config_fields(spec),
        "vtt_qk_scale": QK_SCALE, "vtt_qk_epsilon": QK_EPSILON, **fields,
    }))
    globals()[name] = cfg
    package = __package__.split(".methods.")[0]
    gym.register(id=spec.task_id, entry_point=f"{package}.env:PaperGraspEnv", disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": cfg,
                         "skrl_cfg_entry_point": f"{__package__}.agents:{agent_config}"})
