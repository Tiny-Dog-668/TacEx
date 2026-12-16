"""Vision-query attention over vision plus four tactile tokens, followed by PPO."""

import torch
from torch import nn
from skrl.models.torch import Model, GaussianMixin

from ...models import observations, mlp
from ...protocol import TACTILE_KEYS
from .config import VISION_KEY, DYNAMIC_KEY, WINDOW, FEATURE_DIM


class GelFusionActor(GaussianMixin, Model):
    def __init__(self, observation_space, action_space, device, modality="VTP",
                 tactile_time_window=2, vision_time_window=2, fused_dim=256,
                 num_heads=4, dropout=0.0, mlp_layers=(256, 128, 64)):
        if modality != "VTP" or tactile_time_window != WINDOW or vision_time_window != WINDOW:
            raise ValueError("GelFusion expects four tactile sensors and two-frame visual/tactile history")
        if fused_dim != 256 or num_heads != 4 or dropout != 0.0 or tuple(mlp_layers) != (256, 128, 64):
            raise ValueError("GelFusion architecture differs from the registered paper method")
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(self, clip_actions=False, clip_log_std=True,
                               min_log_std=-20., max_log_std=2., reduction="sum")
        self.modality = modality
        expected = {VISION_KEY: 512, **{key: 512 for key in TACTILE_KEYS},
                    DYNAMIC_KEY: 8, "proprio_obs": 18}
        for key, dim in expected.items():
            if key not in observation_space.spaces or observation_space.spaces[key].shape != (dim,):
                raise ValueError(f"GelFusion observation mismatch: {key}")
        if self.num_actions != 5:
            raise ValueError("GelFusion paper tasks retain five actions")
        def projection():
            return nn.Sequential(nn.LayerNorm(WINDOW * FEATURE_DIM),
                                 nn.Linear(WINDOW * FEATURE_DIM, fused_dim), nn.ELU())
        self.vision_proj = projection()
        self.tactile_proj = nn.ModuleDict({key: projection() for key in TACTILE_KEYS})
        self.attention = nn.MultiheadAttention(fused_dim, num_heads, dropout=dropout, batch_first=True)
        self.mlp = mlp(2 * fused_dim + 8 + 18, mlp_layers)
        self.mu = nn.Linear(64, self.num_actions)
        self.log_std_parameter = nn.Parameter(torch.zeros(self.num_actions))

    def compute(self, inputs, role=""):
        obs = observations(inputs["states"], self.observation_space)
        # Explicit whitelist: neither privileged critic state nor supervision
        # labels/contact ratios can enter this action computation.
        vision = self.vision_proj(obs[VISION_KEY])
        tactile = [self.tactile_proj[key](obs[key]) for key in TACTILE_KEYS]
        context = torch.stack((vision, *tactile), dim=1)  # [B,5,256]
        attended, weights = self.attention(vision[:, None, :], context, context,
                                          need_weights=True, average_attn_weights=False)
        fused = torch.cat((vision, attended[:, 0], obs[DYNAMIC_KEY], obs["proprio_obs"]), dim=-1)
        return self.mu(self.mlp(fused)), self.log_std_parameter, {
            "gelfusion_attention_weights": weights.detach(),  # [B,4,1,5], diagnostic only
        }
