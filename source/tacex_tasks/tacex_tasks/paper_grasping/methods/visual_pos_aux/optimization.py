"""Pixel-safe preprocessing and two learning rates; reuse original PPO updates."""

import math
import torch
from ...models import PaperStateScaler
from ...ppo import PaperPPO


class VisualPositionScaler(PaperStateScaler):
    def __init__(self, size, device=None, **kwargs):
        super().__init__(size, device, **kwargs)
        offset = 0
        for key in sorted(size.spaces):
            dim = size.spaces[key].shape[0]
            if key in ('third_rgb32', 'aux_object_xy'):
                self.probability_slices.append(slice(offset, offset+dim))
            offset += dim


class VisualPositionPPO(PaperPPO):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        visual_lr = float(self.cfg.get('visual_learning_rate', 2.5e-5))
        if not math.isfinite(visual_lr) or visual_lr <= 0:
            raise ValueError('visual_learning_rate must be positive and finite')
        visual = list(self.policy.vision_encoder.parameters())
        visual_ids = {id(p) for p in visual}
        other = [p for p in self.policy.parameters() if id(p) not in visual_ids]
        other.extend(self.value.parameters())
        self.optimizer = torch.optim.Adam([
            {'params': other, 'lr': self._learning_rate, 'name': 'policy_and_value'},
            {'params': visual, 'lr': visual_lr, 'name': 'visual_encoder'},
        ])
        if self._learning_rate_scheduler is not None:
            self.scheduler = self._learning_rate_scheduler(
                self.optimizer, **self.cfg['learning_rate_scheduler_kwargs'])
        self.checkpoint_modules['optimizer'] = self.optimizer
        self.update_microbatch_size = int(self.cfg.get('update_microbatch_size',0))
        if self.update_microbatch_size < 0:
            raise ValueError('update_microbatch_size must be nonnegative')
        if self.update_microbatch_size and self.policy.visual_gradient_checkpointing:
            raise ValueError('Throughput accumulation must disable visual checkpoint recomputation')

    def _update(self, timestep, timesteps):
        if not self.update_microbatch_size:
            return super()._update(timestep,timesteps)
        from .microbatch_update import update
        return update(self,timestep,timesteps)
