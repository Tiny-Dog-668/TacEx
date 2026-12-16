"""Frozen-feature ReTac reciprocal fusion with the shared five-action PPO head.

Only the fusion equations are reproduced. Raw-image TacRecon/InfoNCE, ACT,
CVAE, multi-view encoders and action chunks are outside this comparison.
"""

import torch
from torch import nn
from skrl.models.torch import Model, GaussianMixin

from ...models import observations, mlp
from ...protocol import TACTILE_KEYS
from .config import VISION_KEY, VISION_TOKENS, FEATURE_DIM, EMBED_DIM, NUM_HEADS, GATE_HIDDEN_DIMS
from .fusion import ReciprocalFusion


class ReTacActor(GaussianMixin, Model):
    def __init__(self, observation_space, action_space, device, modality="VTP", embed_dim=512,
                 num_heads=8, gate_hidden_dims=(128, 64), mlp_layers=(256, 128, 64)):
        if (modality != "VTP" or embed_dim != EMBED_DIM or num_heads != NUM_HEADS
                or tuple(gate_hidden_dims) != GATE_HIDDEN_DIMS or tuple(mlp_layers) != (256, 128, 64)):
            raise ValueError("ReTac architecture differs from its registered fusion contract")
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(self, clip_actions=False, clip_log_std=True,
                               min_log_std=-20., max_log_std=2., reduction="sum")
        for key, dim in {VISION_KEY: VISION_TOKENS * FEATURE_DIM,
                         **{key: FEATURE_DIM for key in TACTILE_KEYS}, "proprio_obs": 18}.items():
            if key not in observation_space.spaces or observation_space.spaces[key].shape != (dim,):
                raise ValueError(f"ReTac observation mismatch: {key}")
        if self.num_actions != 5:
            raise ValueError("ReTac paper tasks retain five actions")
        self.modality = modality
        self.visual_projection = nn.Linear(FEATURE_DIM, EMBED_DIM)
        self.touch_projection = nn.Linear(FEATURE_DIM, EMBED_DIM)
        self.visual_position = nn.Parameter(torch.zeros(1, VISION_TOKENS, EMBED_DIM))
        self.sensor_embedding = nn.Parameter(torch.zeros(1, 4, EMBED_DIM))
        nn.init.normal_(self.visual_position, std=.02)
        nn.init.normal_(self.sensor_embedding, std=.02)
        self.fusion = ReciprocalFusion()
        # Adaptation: independently mean-pool Vstar/Tstar, concat proprioception:
        # [B,49,512], [B,4,512], [B,18] -> [B,1042] -> [B,5].
        self.mlp = mlp(2 * EMBED_DIM + 18, mlp_layers)
        self.mu = nn.Linear(64, 5)
        self.log_std_parameter = nn.Parameter(torch.zeros(5))

    def compute(self, inputs, role=""):
        obs = observations(inputs["states"], self.observation_space)
        # Explicit deployable whitelist; no contact, occlusion, time or critic keys.
        proprio = obs["proprio_obs"]
        vision = self.visual_projection(obs[VISION_KEY].reshape(-1, VISION_TOKENS, FEATURE_DIM)) + self.visual_position
        touch = self.touch_projection(torch.stack([obs[key] for key in TACTILE_KEYS], dim=1)) + self.sensor_embedding
        visual_star, touch_star, extra = self.fusion(vision, touch, proprio, inputs.get("return_attention", False))
        fused = torch.cat((visual_star.mean(1), touch_star.mean(1), proprio), dim=-1)
        extra["policy_metrics"] = {"retac_alpha": extra["retac_alpha_values"].mean(),
                                "retac_temperature": extra["retac_temperature"]}
        return self.mu(self.mlp(fused)), self.log_std_parameter, extra
