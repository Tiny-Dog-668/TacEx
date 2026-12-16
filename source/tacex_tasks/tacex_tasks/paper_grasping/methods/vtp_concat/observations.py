"""Cache current frozen features once per control step, including local resets."""

import torch

from ...protocol import TACTILE_KEYS
from .config import VISION_KEY, FEATURE_DIM


class CurrentFrameObservations:
    def __init__(self, num_envs, device):
        self.num_envs = num_envs
        self.values = torch.zeros((num_envs, 4, FEATURE_DIM), device=device)
        self.vision_values = torch.zeros((num_envs, FEATURE_DIM), device=device)
        self.pending = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.last_step = torch.full((num_envs,), -1, dtype=torch.long, device=device)

    def reset(self, env_ids):
        self.values[env_ids] = 0
        self.vision_values[env_ids] = 0
        self.pending[env_ids] = True
        self.last_step[env_ids] = -1

    @torch.no_grad()
    def update(self, vision, tactile, images, step):
        # images retain the shared method interface; no image differences,
        # contact statistics or temporal history are used by this method.
        if vision.shape != (self.num_envs, FEATURE_DIM) or tactile.shape != self.values.shape:
            raise ValueError("VTPConcat expects current vision [N,256] and touch [N,4,256]")
        update = self.pending | (self.last_step != step)
        self.vision_values[update] = vision[update]
        self.values[update] = tactile[update]
        self.last_step[update] = step
        self.pending[update] = False
        return {VISION_KEY: self.vision_values.clone(),
                **{key: self.values[:, i].clone() for i, key in enumerate(TACTILE_KEYS)}}
