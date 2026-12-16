"""Require a matching offline supervised asset before any simulator construction."""

from ...env import PaperGraspEnv, scene_contract
from ...artifacts import json_hash
from ...visual_pretraining.artifact import load_pretrained_metadata


class VisualPretrainedEnv(PaperGraspEnv):
    def __init__(self, cfg, render_mode=None, **kwargs):
        load_pretrained_metadata(cfg.encoder_artifact, cfg.object_name, json_hash(scene_contract(cfg)))
        super().__init__(cfg, render_mode=render_mode, **kwargs)
