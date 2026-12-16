"""Paper baselines and lazily registered comparison methods; legacy tasks retained."""

import gymnasium as gym
from isaaclab.utils import configclass

from .protocol import ALL_TASKS
from .scene import PaperGraspCfg
from .methods import get_method


for _task_id, _spec in ALL_TASKS.items():
    _method = get_method(_spec.policy_variant)
    if _method is not None:
        _method.register_task(_spec)
        continue
    _suffix = {1: "", 2: "NoContact", 3: "TerminalLift35", 4: "Wide150"}[_spec.reward_version]
    _name = f"Paper{_spec.object_name}{_spec.modality}{_spec.vision}{_suffix}Cfg"
    _cfg = configclass(type(_name, (PaperGraspCfg,), {
        "__module__": __name__, "task_id": _task_id, "object_name": _spec.object_name,
        "modality": _spec.modality, "vision_profile": _spec.vision,
        "reward_version": _spec.reward_version,
    }))
    globals()[_name] = _cfg  # Make saved configs importable/pickleable.
    gym.register(id=_task_id, entry_point=f"{__name__}.env:PaperGraspEnv", disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": _cfg,
                         "skrl_cfg_entry_point": f"{__name__}.agents:ppo_{_spec.modality.lower()}.yaml"})
