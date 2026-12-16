"""Direct frozen-feature concatenation -> MLP -> five Gaussian actions."""

import torch
from torch import nn
from skrl.models.torch import Model, GaussianMixin

from ...models import observations, mlp
from ...protocol import TACTILE_KEYS
from .config import VISION_KEY, FEATURE_DIM, ACTOR_INPUT_DIM


class VTPConcatActor(GaussianMixin, Model):
    def __init__(self, observation_space, action_space, device, modality="VTP",
                 mlp_layers=(256, 128, 64)):
        if modality != "VTP" or tuple(mlp_layers) != (256, 128, 64):
            raise ValueError("VTPConcat architecture differs from the registered baseline")
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(self, clip_actions=False, clip_log_std=True,
                               min_log_std=-20., max_log_std=2., reduction="sum")
        self.modality = modality
        expected = {VISION_KEY: FEATURE_DIM, **{key: FEATURE_DIM for key in TACTILE_KEYS},
                    "proprio_obs": 18}
        for key, dim in expected.items():
            if key not in observation_space.spaces or observation_space.spaces[key].shape != (dim,):
                raise ValueError(f"VTPConcat observation mismatch: {key}")
        if self.num_actions != 5:
            raise ValueError("VTPConcat retains the paper protocol's five actions")
        self.mlp = mlp(ACTOR_INPUT_DIM, mlp_layers)
        self.mu = nn.Linear(64, 5)
        self.log_std_parameter = nn.Parameter(torch.zeros(5))

    def compute(self, inputs, role=""):
        obs = observations(inputs["states"], self.observation_space)
        # Explicit action whitelist. The shared state scaler normalizes these
        # features; concatenate directly, without branch projections or GRUs.
        features = torch.cat([obs[key] for key in (VISION_KEY, *TACTILE_KEYS, "proprio_obs")], dim=-1)
        return self.mu(self.mlp(features)), self.log_std_parameter, {}
