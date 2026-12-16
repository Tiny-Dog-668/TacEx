"""Independent cached-feature VTP experiment; original physical contracts."""

from pathlib import Path
from ..visual_pos_aux.config import (validate, parameters, task_name, actor_keys,
    observation_dims, observation_state, encode_features, observation_extras,
    supervision, initialize_actor, state_preprocessor_class, validate_observations)

POLICY_VARIANT = 'vtp_visual_pos_sup'
ACTOR_CLASS_NAME = 'VTPVisualPosSupActor'
ACTOR_INPUT_DIM = 274
FUSION_EQUATION = 'concat(alpha*T+(1-alpha)*Tcross,P)'
TASK_METHOD = 'VTP-VisualPosSup'
USES_BASELINE_OBSERVATIONS = False
REQUIRES_OCCLUSION_PREDICTOR = True
SUPPORTS_ALPHA_RECORDING = True
TRAINABLE_VISUAL = True
VISUAL_SUPERVISION_ONLY = True
RAW_STATE_KEYS = ('third_rgb32', 'aux_object_xy', 'aux_occlusion_gt', 'tactile_contact_ratio')
AGENT_CONFIG = Path(__file__).parent / 'agents/ppo_vtp.yaml'
ALPHA_SCHEMA = {'alpha': 'tactile-only weight; cross-modal weight=1-alpha',
                'equation': FUSION_EQUATION}


def task_parameters(objects):
    return parameters(objects, POLICY_VARIANT)


def task_id(spec):
    return task_name(spec, TASK_METHOD)


def actor_class():
    from .actor import VTPVisualPosSupActor
    return VTPVisualPosSupActor


def agent_class():
    from .optimization import SupervisedVisualPPO
    return SupervisedVisualPPO


def register_task(spec):
    from .registration import register_task as register
    return register(spec)
