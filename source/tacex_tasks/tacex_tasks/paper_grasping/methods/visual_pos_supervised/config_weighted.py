"""WeightedConcat with separately supervised visual encoding."""

from pathlib import Path
from .config import (validate, parameters, task_name, actor_keys, observation_dims,
    observation_state, encode_features, observation_extras, supervision,
    initialize_actor, state_preprocessor_class, validate_observations, agent_class,
    register_task)

POLICY_VARIANT = 'vtp_weighted_concat_visual_pos_sup'
ACTOR_CLASS_NAME = 'VTPWeightedConcatVisualPosSupActor'
ACTOR_INPUT_DIM = 530
FUSION_EQUATION = 'concat(alpha*T,(1-alpha)*Tcross,P)'
TASK_METHOD = 'VTP-WeightedConcat-VisualPosSup'
USES_BASELINE_OBSERVATIONS = False
REQUIRES_OCCLUSION_PREDICTOR = True
SUPPORTS_ALPHA_RECORDING = True
TRAINABLE_VISUAL = True
VISUAL_SUPERVISION_ONLY = True
RAW_STATE_KEYS = ('third_rgb32', 'aux_object_xy', 'aux_occlusion_gt', 'tactile_contact_ratio')
AGENT_CONFIG = Path(__file__).parent / 'agents/ppo_weighted.yaml'
ALPHA_SCHEMA = {'alpha': 'tactile-only weight; cross-modal weight=1-alpha',
                'equation': FUSION_EQUATION}


def task_parameters(objects):
    return parameters(objects, POLICY_VARIANT)


def task_id(spec):
    return task_name(spec, TASK_METHOD)


def actor_class():
    from .actor import VTPWeightedConcatVisualPosSupActor
    return VTPWeightedConcatVisualPosSupActor
