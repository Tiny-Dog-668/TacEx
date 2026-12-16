"""Ground-truth state -> shared-width MLP -> five Gaussian actions."""

import torch
from torch import nn
from skrl.models.torch import GaussianMixin, Model

from ...models import mlp, observations
from .config import ACTOR_INPUT_DIM, INPUT_KEYS, INPUT_DIMS


class PrivilegedStateActor(GaussianMixin, Model):
    def __init__(self, observation_space, action_space, device, modality="P",
                 mlp_layers=(256, 128, 64)):
        if modality != "P" or tuple(mlp_layers) != (256, 128, 64):
            raise ValueError("PrivilegedState architecture differs from its registered contract")
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(self, clip_actions=False, clip_log_std=True,
                               min_log_std=-20., max_log_std=2., reduction="sum")
        for key, dim in zip(INPUT_KEYS, INPUT_DIMS):
            if key not in observation_space.spaces or observation_space.spaces[key].shape != (dim,):
                raise ValueError(f"PrivilegedState observation mismatch: {key}")
        if self.num_actions != 5:
            raise ValueError("PrivilegedState retains the paper protocol's five actions")
        self.modality = modality
        self.mlp = mlp(ACTOR_INPUT_DIM, mlp_layers)
        self.mu = nn.Linear(64, 5)
        self.log_std_parameter = nn.Parameter(torch.zeros(5))

    def compute(self, inputs, role=""):
        obs = observations(inputs["states"], self.observation_space)
        # Eight state blocks [B,18/3/4/3/3/4/3/3] -> [B,41] -> [B,5].
        # The scaler normalizes per-coordinate BEFORE this explicit whitelist.
        # Absolute object/hand positions, labels and trial IDs are never read.
        features = torch.cat([obs[key] for key in INPUT_KEYS], dim=-1)
        return self.mu(self.mlp(features)), self.log_std_parameter, {}
