"""Current-frame feature cache plus measured depth contact areas; no history."""

import torch

from ..vtp_concat.observations import CurrentFrameObservations
from ..visuotactile_rl.observations import contact_gate
from .config import CONTACT_KEY


class GroupedTactileObservations(CurrentFrameObservations):
    def __init__(self, num_envs, device):
        super().__init__(num_envs, device)
        self.ratios = torch.zeros((num_envs, 4), device=device)

    def reset(self, env_ids):
        super().reset(env_ids)
        self.ratios[env_ids] = 0

    @torch.no_grad()
    def update(self, vision, tactile, images, step, **depth):
        if not torch.isfinite(vision).all() or not torch.isfinite(tactile).all():
            raise ValueError("Nonfinite grouped tactile encoder features")
        _, ratios = contact_gate(**depth)  # [N,4], millimetre indentation measurement.
        if ratios.shape != self.ratios.shape:
            raise ValueError("Grouped tactile contact batch differs from the environment")
        update = self.pending | (self.last_step != step)
        result = super().update(vision, tactile, images, step)
        self.ratios[update] = ratios[update]
        result[CONTACT_KEY] = self.ratios.clone()
        return result
