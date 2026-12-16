"""Validate and construct spatial encoders before starting the simulator."""

from ...env import PaperGraspEnv, scene_contract
from ...artifacts import json_hash
from ...tactile_pretraining.artifact import spatial_encoders
from .. import get_method


class SpatialPretrainedEnv(PaperGraspEnv):
    def __init__(self, cfg, render_mode=None, **kwargs):
        method = get_method(cfg.policy_variant)
        self._spatial_encoders = spatial_encoders(
            cfg.encoder_artifact, cfg.object_name, json_hash(scene_contract(cfg)),
            method.SPATIAL_TACTILE, pool_size=getattr(method, 'TACTILE_POOL', 4))
        super().__init__(cfg, render_mode=render_mode, **kwargs)

    def _selective_encoders(self, cfg):
        return self._spatial_encoders
