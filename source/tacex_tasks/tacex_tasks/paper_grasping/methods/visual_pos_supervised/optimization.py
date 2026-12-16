"""Two disjoint optimizers and action-aligned rollout feature caching."""

import math
import torch

from ...ppo import PaperPPO


class SupervisedVisualPPO(PaperPPO):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self._random_timesteps or self.secondary_memories:
            raise ValueError('VisualPosSup requires policy collection and a single rollout memory')
        visual_lr = float(self.cfg.get('visual_learning_rate', 2.5e-5))
        self.visual_learning_epochs = int(self.cfg.get('visual_learning_epochs', 1))
        self.visual_microbatch_size = int(self.cfg.get('visual_supervised_microbatch_size', 128))
        if (not math.isfinite(visual_lr) or visual_lr <= 0 or self.visual_learning_epochs < 1
                or self.visual_microbatch_size < 1):
            raise ValueError('Visual supervised learning settings must be positive and finite')
        self.visual_parameters = self.policy.supervised_parameters()
        visual_ids = {id(p) for p in self.visual_parameters}
        self.ppo_parameters = [p for p in self.policy.parameters() if id(p) not in visual_ids]
        self.ppo_parameters.extend(self.value.parameters())
        self.optimizer = torch.optim.Adam(self.ppo_parameters, lr=self._learning_rate)
        self.supervised_optimizer = torch.optim.Adam(self.visual_parameters, lr=visual_lr)
        if self._learning_rate_scheduler is not None:
            self.scheduler = self._learning_rate_scheduler(
                self.optimizer, **self.cfg['learning_rate_scheduler_kwargs'])
        self.checkpoint_modules['optimizer'] = self.optimizer
        self.checkpoint_modules['supervised_optimizer'] = self.supervised_optimizer
        self._pending_visual_features = None

    def init(self, trainer_cfg=None):
        super().init(trainer_cfg=trainer_cfg)
        if self.memory is not None:
            # [T,N,256], additional private memory; public observations stay RGB32.
            self.memory.create_tensor(name='visual_features', size=256, dtype=torch.float32)

    def act(self, states, timestep, timesteps):
        actions, log_prob, outputs = super().act(states, timestep, timesteps)
        if self.memory is not None:
            self._pending_visual_features = outputs['visual_features'].detach().clone()
        return actions, log_prob, outputs

    def record_transition(self, states, actions, rewards, next_states, terminated, truncated,
                          infos, timestep, timesteps):
        if self.memory is None:
            return super().record_transition(states, actions, rewards, next_states, terminated,
                                             truncated, infos, timestep, timesteps)
        features = self._pending_visual_features
        if features is None or features.shape != (self.memory.num_envs, 256):
            raise RuntimeError('Record each full vector step immediately after its policy action')
        index = self.memory.memory_index
        super().record_transition(states, actions, rewards, next_states, terminated,
                                 truncated, infos, timestep, timesteps)
        # Parent writes all PPO fields and advances the ring once. Copy into
        # the captured row, including the final row when the cursor wraps to 0.
        self.memory.get_tensor_by_name('visual_features')[index].copy_(features)
        self._pending_visual_features = None

    def _update(self, timestep, timesteps):
        from .update import update
        return update(self)
