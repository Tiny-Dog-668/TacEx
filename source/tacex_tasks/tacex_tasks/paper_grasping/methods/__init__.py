"""Lazy method lookup shared by registration, observations and policy construction.

Method configuration modules must be simulator-independent. Isaac imports belong
in each method's registration module, which is loaded only during task registration.
"""

from importlib import import_module

_METHODS = {"vtp_dual_pretrained": ".spatial_pretrained.config_global",
            "vtp_visual_pretrained_spatial": ".spatial_pretrained.config_visual",
            "vtp_dual_pretrained_spatial": ".spatial_pretrained.config_dual",
            "vtp_visual_pretrained": ".visual_pretrained.config",
            "vtp_weighted_concat_visual_pretrained": ".visual_pretrained.config_weighted",
            "vtp_visual_pos_sup": ".visual_pos_supervised.config",
            "vtp_weighted_concat_visual_pos_sup": ".visual_pos_supervised.config_weighted",
            "vtp_visual_pos_aux": ".visual_pos_aux.config",
            "vtp_weighted_concat_visual_pos_aux": ".visual_pos_aux.config_weighted",
            "vtp_vision_concat": ".vtp_vision_concat.config", "vtp_visual_weighted_concat": ".vtp_visual_weighted_concat.config", "vtp_weighted_concat": ".vtp_weighted_concat.config", "vtp_noalpha": ".vtp_noalpha.config", "vtp_nogru": ".vtp_nogru.config", "privileged_state": ".privileged_state.config", "grouped_tactile_gate": ".grouped_tactile_gate.config", "vtp_per_sensor_3frame": ".vtp_per_sensor_3frame.config", "retac": ".retac.config", "gelfusion": ".gelfusion.config", "visuotactile_rl": ".visuotactile_rl.config", "vtt": ".vtt.config",
            "vtp_concat": ".vtp_concat.config", "vt_legacy": ".vt_legacy.config",
            "reliability_gate": ".reliability_gate.config", "reliability_cross": ".reliability_cross.config",
            "gelfusion_qknorm": ".gelfusion_qknorm.config", "vtt_qknorm": ".vtt_qknorm.config",
            "vtt_qknorm_dim256": ".vtt_qknorm.config_dim256",
            "visuotactile_rl_nogate": ".visuotactile_rl.config_nogate"}


def get_method(policy_variant="default"):
    if policy_variant == "default":
        return None
    if policy_variant not in _METHODS:
        raise ValueError(f"Unknown paper policy variant: {policy_variant}")
    return import_module(_METHODS[policy_variant], __package__)


def task_parameters(objects):
    return [parameters for variant in _METHODS
            for parameters in get_method(variant).task_parameters(objects)]


def requires_occlusion_predictor(cfg):
    method = get_method(getattr(cfg, "policy_variant", "default"))
    return cfg.modality == "VTP" and (method is None or method.REQUIRES_OCCLUSION_PREDICTOR)
