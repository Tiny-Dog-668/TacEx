"""Three objects for each tactile initialization; physics/reward/action inherited unchanged."""

import gymnasium as gym
from isaaclab.utils import configclass
from ...scene import PaperGraspCfg
from .. import get_method


def register_task(spec):
    method = get_method(spec.policy_variant)
    name = f'Paper{method.TASK_METHOD.replace("-", "")}{spec.object_name}Downsample32Wide150Cfg'
    cfg = configclass(type(name, (PaperGraspCfg,), {
        '__module__': __name__, 'task_id': spec.task_id, 'object_name': spec.object_name,
        'modality': spec.modality, 'vision_profile': spec.vision,
        'reward_version': spec.reward_version, 'policy_variant': spec.policy_variant,
        'visual_pretrained_fusion': method.FUSION_EQUATION,
        'visual_pretrained_actor_input_dim': method.ACTOR_INPUT_DIM,
    }))
    globals()[name] = cfg
    gym.register(id=spec.task_id, entry_point=f'{__package__}.env:SpatialPretrainedEnv',
                 disable_env_checker=True, kwargs={'env_cfg_entry_point': cfg,
                    'skrl_cfg_entry_point': f'{__package__}.agents:{method.AGENT_CONFIG.name}'})
