"""Two-frame histories and per-sensor binary RGB difference statistics."""

import torch

from ...protocol import TACTILE_KEYS
from .config import VISION_KEY, DYNAMIC_KEY, WINDOW, FEATURE_DIM, DIFF_THRESHOLD


class GelFusionObservations:
    def __init__(self, num_envs, device):
        self.num_envs = num_envs
        self.values = torch.zeros((num_envs, 4, WINDOW, FEATURE_DIM), device=device)
        self.vision_values = torch.zeros((num_envs, WINDOW, FEATURE_DIM), device=device)
        self.dynamic_stats = torch.zeros((num_envs, 8), device=device)
        self.previous_images = None
        self.pending = torch.ones(num_envs, device=device, dtype=torch.bool)
        self.last_step = torch.full((num_envs,), -1, device=device, dtype=torch.long)

    def reset(self, env_ids):
        self.values[env_ids] = 0
        self.vision_values[env_ids] = 0
        self.dynamic_stats[env_ids] = 0
        if self.previous_images is not None:
            self.previous_images[env_ids] = 0
        self.pending[env_ids] = True
        self.last_step[env_ids] = -1

    @torch.no_grad()
    def update(self, vision, tactile, images, step):
        """Inputs: [N,256], [N,4,256], [N,4,3,H,W] RGB in [0,1].

        Each lane advances once per control step. Reset lanes reseed both frames
        from this episode's first image; other lanes retain their own history.
        """
        if vision.shape != (self.num_envs, FEATURE_DIM) or tactile.shape != (self.num_envs, 4, FEATURE_DIM):
            raise ValueError("GelFusion feature dimensions do not match the two-frame contract")
        if images.ndim != 5 or images.shape[:3] != (self.num_envs, 4, 3):
            raise ValueError("Expected four RGB tactile images per environment")
        if self.previous_images is None:
            self.previous_images = torch.zeros_like(images)
        elif self.previous_images.shape != images.shape:
            raise ValueError("Tactile image shape changed during the experiment")
        pending = self.pending.clone()
        advance = ~pending & (self.last_step != step)
        self.values[pending] = tactile[pending, :, None, :]
        self.vision_values[pending] = vision[pending, None, :]
        self.dynamic_stats[pending] = 0
        self.previous_images[pending] = images[pending]

        self.values[advance, :, 0] = self.values[advance, :, 1].clone()
        self.values[advance, :, 1] = tactile[advance]
        self.vision_values[advance, 0] = self.vision_values[advance, 1].clone()
        self.vision_values[advance, 1] = vision[advance]
        delta = (images[advance] - self.previous_images[advance]).abs().mean(dim=2)
        binary = (delta >= DIFF_THRESHOLD).float()
        mean = binary.mean(dim=(-1, -2))
        # Population variance of a binary mask is p*(1-p). It does not provide
        # independent information about the spatial arrangement of changed pixels.
        variance = mean * (1. - mean)
        self.dynamic_stats[advance] = torch.stack((mean, variance), dim=-1).reshape(-1, 8)
        self.previous_images[advance] = images[advance]
        self.last_step[pending | advance] = step
        self.pending[pending] = False
        # Return snapshots, not views into state that will change at the next step.
        return {VISION_KEY: self.vision_values.reshape(self.num_envs, -1).clone(),
                **{key: self.values[:, i].reshape(self.num_envs, -1).clone()
                   for i, key in enumerate(TACTILE_KEYS)},
                DYNAMIC_KEY: self.dynamic_stats.clone()}
