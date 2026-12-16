"""Independent two-tier cabinet extraction task."""
import gymnasium as gym
from .protocol import TASK_ID, LEGACY_TASK_ID
from .scene import CabinetCfg, LegacyCabinetCfg

for task_id, config in ((TASK_ID, CabinetCfg), (LEGACY_TASK_ID, LegacyCabinetCfg)):
    gym.register(id=task_id, entry_point=f'{__name__}.env:CabinetEnv', disable_env_checker=True,
                 kwargs={'env_cfg_entry_point': config,
                         'skrl_cfg_entry_point': f'{__name__}.agents:ppo.yaml'})
