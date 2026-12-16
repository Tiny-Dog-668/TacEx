"""Isaac-dependent task registration, imported only when registering tasks."""

import gymnasium as gym
from isaaclab.utils import configclass

from ...scene import PaperGraspCfg
from .config import (SOURCE_COMMIT,TOKEN_ORDER,TIME_MODULUS,PAIR_TOLERANCE,
                     INDENTATION_THRESHOLD_MM,CONTACT_AREA_THRESHOLD,CONTACT_DEFINITION)


def config_fields(spec):
    return {
        "task_id":spec.task_id,"object_name":spec.object_name,
        "modality":spec.modality,"vision_profile":spec.vision,"reward_version":spec.reward_version,
        "policy_variant":spec.policy_variant,"vtt_source_commit":SOURCE_COMMIT,"vtt_token_order":TOKEN_ORDER,
        "vtt_pair_time_modulus":TIME_MODULUS,"vtt_pair_tolerance":PAIR_TOLERANCE,
        "vtt_pairing":"random_minibatch_other_time_and_distinct_raw_touch;cross_lane_episode_allowed",
        "vtt_indentation_threshold_mm":INDENTATION_THRESHOLD_MM,
        "vtt_contact_area_threshold":CONTACT_AREA_THRESHOLD,"vtt_contact_definition":CONTACT_DEFINITION,
        "vtt_feature_layout":"current_frame_7x7_row_major_256;four_current_touch_256",
    }


def register_task(spec):
    name = f"PaperVTT{spec.object_name}{spec.vision}Wide150Cfg"
    cfg = configclass(type(name,(PaperGraspCfg,),{"__module__":__name__,**config_fields(spec)}))
    globals()[name] = cfg
    package = __package__.split(".methods.")[0]
    gym.register(id=spec.task_id,entry_point=f"{package}.env:PaperGraspEnv",disable_env_checker=True,
        kwargs={"env_cfg_entry_point":cfg,"skrl_cfg_entry_point":f"{__package__}.agents:ppo.yaml"})
