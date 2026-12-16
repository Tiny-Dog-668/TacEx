"""Three visual frames and four independently compressed tactile histories.

Keep the NoGate visual projection and input preprocessing. Each sensor has its
own 768->256 projection; concatenate the four outputs without cross-sensor
compression before the action MLP. No gate, attention, GRU or auxiliary loss.
"""

import torch
from torch import nn
from skrl.models.torch import Model, GaussianMixin

from ...models import observations, mlp
from ...protocol import TACTILE_KEYS
from .config import VISION_KEY, GATE_KEY, WINDOW, FEATURE_DIM, ACTOR_INPUT_DIM


class VTPPerSensor3FrameActor(GaussianMixin, Model):
    def __init__(self, observation_space, action_space, device, modality="VTP",
                 tactile_time_window=3, vision_time_window=3, fused_dim=256,
                 mlp_layers=(256, 128, 64)):
        if (modality != "VTP" or tactile_time_window != WINDOW or vision_time_window != WINDOW
                or fused_dim != FEATURE_DIM or tuple(mlp_layers) != (256, 128, 64)):
            raise ValueError("Per-sensor three-frame architecture differs from its registered contract")
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(self, clip_actions=False, clip_log_std=True,
                               min_log_std=-20., max_log_std=2., reduction="sum")
        expected = {VISION_KEY: WINDOW * FEATURE_DIM,
                    **{key: WINDOW * FEATURE_DIM for key in TACTILE_KEYS},
                    GATE_KEY: 1, "proprio_obs": 18}
        for key, dim in expected.items():
            if key not in observation_space.spaces or observation_space.spaces[key].shape != (dim,):
                raise ValueError(f"Per-sensor three-frame observation mismatch: {key}")
        if self.num_actions != 5:
            raise ValueError("Per-sensor three-frame paper tasks retain five actions")
        self.modality = modality

        def projection():
            return nn.Sequential(nn.LayerNorm(WINDOW * FEATURE_DIM),
                                 nn.Linear(WINDOW * FEATURE_DIM, fused_dim), nn.ELU())

        self.vision_proj = projection()
        self.tactile_projections = nn.ModuleDict({key: projection() for key in TACTILE_KEYS})
        self.mlp = mlp(ACTOR_INPUT_DIM, mlp_layers)
        self.mu = nn.Linear(64, self.num_actions)
        self.log_std_parameter = nn.Parameter(torch.zeros(self.num_actions))

    def compute(self, inputs, role=""):
        obs = observations(inputs["states"], self.observation_space)
        vision = self.vision_proj(obs[VISION_KEY])  # [B,3*256] -> [B,256]
        # Four independent [B,3*256] -> [B,256] projections, fixed sensor order.
        tactile = [self.tactile_projections[key](obs[key]) for key in TACTILE_KEYS]
        # [B,256] + four [B,256] + [B,18] -> [B,1298] -> [B,5].
        # Contact flags, labels and privileged critic state never enter this path.
        fused = torch.cat((vision, *tactile, obs["proprio_obs"]), dim=-1)
        return self.mu(self.mlp(fused)), self.log_std_parameter, {}
