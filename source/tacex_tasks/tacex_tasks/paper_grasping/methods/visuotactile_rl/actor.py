"""MultiPath-style fusion with a contact hard gate; frozen features and PPO."""

import torch
from torch import nn
from skrl.models.torch import Model, GaussianMixin

from ...models import observations, mlp
from ...protocol import TACTILE_KEYS
from .config import VISION_KEY, GATE_KEY, WINDOW, FEATURE_DIM


class VisuotactileRLActor(GaussianMixin, Model):
    use_contact_gate = True

    def __init__(self, observation_space, action_space, device, modality="VTP",
                 tactile_time_window=3, vision_time_window=3, fused_dim=256,
                 mlp_layers=(256, 128, 64)):
        if (modality != "VTP" or tactile_time_window != WINDOW or vision_time_window != WINDOW
                or fused_dim != 256 or tuple(mlp_layers) != (256, 128, 64)):
            raise ValueError("Visuotactile-RL architecture differs from the registered three-frame method")
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(self, clip_actions=False, clip_log_std=True,
                               min_log_std=-20., max_log_std=2., reduction="sum")
        self.modality = modality
        expected = {VISION_KEY: 768, **{key: 768 for key in TACTILE_KEYS},
                    GATE_KEY: 1, "proprio_obs": 18}
        for key, dim in expected.items():
            if key not in observation_space.spaces or observation_space.spaces[key].shape != (dim,):
                raise ValueError(f"Visuotactile-RL observation mismatch: {key}")
        if self.num_actions != 5:
            raise ValueError("Visuotactile-RL paper tasks retain five actions")
        def projection(size):
            return nn.Sequential(nn.LayerNorm(size), nn.Linear(size, fused_dim), nn.ELU())
        self.vision_proj = projection(WINDOW * FEATURE_DIM)
        self.tactile_proj = projection(4 * WINDOW * FEATURE_DIM)
        self.mlp = mlp(2 * fused_dim + 18, mlp_layers)
        self.mu = nn.Linear(64, self.num_actions)
        self.log_std_parameter = nn.Parameter(torch.zeros(self.num_actions))

    def compute(self, inputs, role=""):
        obs = observations(inputs["states"], self.observation_space)
        vision = self.vision_proj(obs[VISION_KEY])
        tactile = self.tactile_proj(torch.cat([obs[key] for key in TACTILE_KEYS], dim=-1))
        # The no-gate task keeps the same observation schema and learned parameters.
        # [B,1] effective gate scales the projected [B,256] tactile features.
        gate = obs[GATE_KEY] if self.use_contact_gate else torch.ones_like(obs[GATE_KEY])
        tactile = tactile * gate
        fused = torch.cat((vision, tactile, obs["proprio_obs"]), dim=-1)  # [B,530]
        return self.mu(self.mlp(fused)), self.log_std_parameter, {GATE_KEY: gate.detach()}


class VisuotactileRLNoGateActor(VisuotactileRLActor):
    use_contact_gate = False
