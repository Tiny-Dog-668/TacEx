"""Historical tactile projection followed by visual/tactile/proprio fusion."""

import torch
from torch import nn
from skrl.models.torch import Model, GaussianMixin

from ...models import observations, mlp
from ...protocol import TACTILE_KEYS
from .config import VISION_KEY, FEATURE_DIM, TACTILE_LATENT_DIM, ACTOR_INPUT_DIM


class VTLegacyActor(GaussianMixin, Model):
    def __init__(self, observation_space, action_space, device, modality="VTP",
                 tactile_latent_dim=256, mlp_layers=(512, 256, 128, 64)):
        if (modality != "VTP" or tactile_latent_dim != TACTILE_LATENT_DIM
                or tuple(mlp_layers) != (512, 256, 128, 64)):
            raise ValueError("VTLegacy must retain the registered historical VT architecture")
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(self, clip_actions=False, clip_log_std=True,
                               min_log_std=-20., max_log_std=2., reduction="sum")
        self.modality = modality
        expected = {VISION_KEY: FEATURE_DIM, **{key: FEATURE_DIM for key in TACTILE_KEYS},
                    "proprio_obs": 18}
        for key, dim in expected.items():
            if key not in observation_space.spaces or observation_space.spaces[key].shape != (dim,):
                raise ValueError(f"VTLegacy observation mismatch: {key}")
        if self.num_actions != 5:
            raise ValueError("VTLegacy retains the paper protocol's five actions")
        # The historical plain VT has no LayerNorm, visual projection or GRU.
        self.tactile_projection = nn.Sequential(nn.Linear(4 * FEATURE_DIM, TACTILE_LATENT_DIM), nn.ELU())
        self.mlp = mlp(ACTOR_INPUT_DIM, mlp_layers)
        self.mu = nn.Linear(64, 5)
        self.log_std_parameter = nn.Parameter(torch.zeros(5))

    def compute(self, inputs, role=""):
        obs = observations(inputs["states"], self.observation_space)
        # [N,4*256] -> [N,256]. Compression sees touch only, before fusion.
        touch = self.tactile_projection(torch.cat([obs[key] for key in TACTILE_KEYS], dim=-1))
        # Historical fusion order: visual256 + tactile256 + proprio18 = 530.
        features = torch.cat((obs[VISION_KEY], touch, obs["proprio_obs"]), dim=-1)
        return self.mu(self.mlp(features)), self.log_std_parameter, {}
