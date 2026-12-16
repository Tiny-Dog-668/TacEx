"""Current spatial and tactile feature cache; no history or auxiliary labels."""

import torch

from ...protocol import TACTILE_KEYS
from ..vtp_concat.observations import CurrentFrameObservations
from .config import VISION_KEY, VISION_TOKENS, FEATURE_DIM


class ReTacObservations(CurrentFrameObservations):
    def __init__(self, num_envs, device):
        super().__init__(num_envs, device)
        self.vision_values = torch.zeros((num_envs, VISION_TOKENS * FEATURE_DIM), device=device)

    @torch.no_grad()
    def update(self, vision, tactile, images, step):
        # [N,49,256] -> [N,12544]; parent caches four [N,256] touch features.
        if vision.shape != (self.num_envs, VISION_TOKENS, FEATURE_DIM):
            raise ValueError("ReTac expects current vision [N,49,256]")
        if tactile.shape != self.values.shape:
            raise ValueError("ReTac expects current touch [N,4,256]")
        update = self.pending | (self.last_step != step)
        self.vision_values[update] = vision.flatten(1)[update]
        self.values[update] = tactile[update]
        self.last_step[update] = step
        self.pending[update] = False
        return {VISION_KEY: self.vision_values.clone(),
                **{key: self.values[:, i].clone() for i, key in enumerate(TACTILE_KEYS)}}
