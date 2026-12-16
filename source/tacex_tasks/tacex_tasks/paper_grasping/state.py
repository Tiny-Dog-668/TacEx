"""Episode-local tensor state, independently testable without Isaac Sim."""

import torch


class TactileHistory:
    def __init__(self, num_envs, device, window=10):
        self.values = torch.zeros((num_envs, 4, window, 256), device=device)
        self.pending = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.last_step = torch.full((num_envs,), -1, device=device, dtype=torch.long)

    def reset(self, env_ids):
        self.pending[env_ids] = True
        self.last_step[env_ids] = -1
        self.values[env_ids] = 0

    def update(self, features, step):
        """features [N,4,256]; advance once per control step, including partial resets."""
        pending = self.pending.clone()
        self.values[pending] = features[pending, :, None, :]
        advance = (~pending) & (self.last_step != step)
        self.values[advance, :, :-1] = self.values[advance, :, 1:].clone()
        self.values[advance, :, -1] = features[advance]
        self.last_step.fill_(step)
        self.pending.zero_()
        return self.values


class EpisodeState:
    def __init__(self, num_envs, device):
        self.hold = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.success = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.dropped = torch.zeros_like(self.success)
        self.max_height = torch.full((num_envs,), -float("inf"), device=device)

    def reset(self, env_ids):
        self.hold[env_ids] = 0
        self.success[env_ids] = False
        self.dropped[env_ids] = False
        self.max_height[env_ids] = -float("inf")

    def update(self, heights, threshold, hold_steps=5):
        above = heights > threshold
        self.hold = torch.where(above, (self.hold + 1).clamp(max=hold_steps), 0)
        self.success |= self.hold >= hold_steps
        drop = self.success & ~above & ~self.dropped
        self.dropped |= drop
        self.max_height = torch.maximum(self.max_height, heights)
        return above, drop


class TerminalEpisodeState(EpisodeState):
    """Confirmed success is advanced once per physics transition, before dones."""

    def __init__(self, num_envs, device):
        super().__init__(num_envs, device)
        self.last_step = torch.full((num_envs,), -1, dtype=torch.long, device=device)
        self.success_event = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.bonus_paid = torch.zeros_like(self.success)

    def reset(self, env_ids):
        super().reset(env_ids)
        self.last_step[env_ids] = -1
        self.success_event[env_ids] = False
        self.bonus_paid[env_ids] = False

    def advance(self, heights, threshold, hold_steps, step):
        # [N] heights are env-local center heights. Match sim2real's inclusive
        # millimeter boundary with a 1 um tolerance for float32 subtraction.
        advance = self.last_step != step
        above = heights >= threshold - 1e-6
        hold = torch.where(above, (self.hold + 1).clamp(max=hold_steps), 0)
        self.hold = torch.where(advance, hold, self.hold)
        event = ~self.success & (self.hold >= hold_steps)
        self.success_event = torch.where(advance, event, self.success_event)
        self.success |= advance & event
        self.max_height = torch.where(advance, torch.maximum(self.max_height, heights), self.max_height)
        self.last_step.fill_(step)

    def take_success_bonus(self):
        event = self.success_event & ~self.bonus_paid
        self.bonus_paid |= event
        return event
