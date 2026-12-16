"""Original WeightedConcat PPO with offline pretrained frozen vision."""

from pathlib import Path
from .config import (validate, actor_keys, observation_dims, observation_state, parameters,
                     task_name, register_task)

POLICY_VARIANT = 'vtp_weighted_concat_visual_pretrained'
ACTOR_CLASS_NAME = 'VTPWeightedConcatActor'
ACTOR_INPUT_DIM = 530
FUSION_EQUATION = 'concat(alpha*T,(1-alpha)*Tcross,P)'
TASK_METHOD = 'VTP-WeightedConcat-VisualPretrained'
USES_BASELINE_OBSERVATIONS = True
REQUIRES_OCCLUSION_PREDICTOR = True
SUPPORTS_ALPHA_RECORDING = True
PRETRAINED_VISUAL = True
RAW_STATE_KEYS = ('aux_occlusion_gt', 'tactile_contact_ratio')
AGENT_CONFIG = Path(__file__).parent/'agents/ppo_weighted.yaml'
ALPHA_SCHEMA = {'alpha': 'tactile-only weight; cross-modal weight=1-alpha', 'equation': FUSION_EQUATION}


def task_parameters(objects):
    return parameters(objects, POLICY_VARIANT)


def task_id(spec):
    return task_name(spec, TASK_METHOD)


def actor_class():
    from ..vtp_weighted_concat.actor import VTPWeightedConcatActor
    return VTPWeightedConcatActor
