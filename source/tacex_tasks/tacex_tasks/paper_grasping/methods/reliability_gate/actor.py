"""Contact-constrained gate; optional tactile-Q attention over 49 visual KV tokens."""

import torch
from torch import nn
from torch.nn import functional as F
from skrl.models.torch import GaussianMixin, Model

from ...models import observations, mlp
from ...protocol import TACTILE_KEYS
from .config import WINDOW, FEATURE_DIM, VISION_TOKENS, VISION_KEY, SPATIAL_KEY, CONTACT_KEY, LABEL_KEY


class ReliabilityGateActor(GaussianMixin, Model):
    """Alpha is a feature-path coefficient, not a measured causal importance."""

    def __init__(self, observation_space, action_space, device, modality="VTP",
                 tactile_time_window=10, tactile_gru_hidden_dim=64, tactile_gru_layers=2,
                 tactile_latent_dim=128, fused_dim=256, num_heads=4, attention_mlp_dim=512,
                 occlusion_hidden_dim=128, gate_hidden_dim=64, mlp_layers=(256, 128, 64),
                 contact_area_threshold=.01, occlusion_aux_weight=1.0):
        architecture = (tactile_time_window, tactile_gru_hidden_dim, tactile_gru_layers, tactile_latent_dim,
                        fused_dim, num_heads, attention_mlp_dim, occlusion_hidden_dim, gate_hidden_dim)
        if modality != "VTP" or architecture != (10, 64, 2, 128, 256, 4, 512, 128, 64):
            raise ValueError("Reliability actor architecture differs from its registered contract")
        if tuple(mlp_layers) != (256, 128, 64) or contact_area_threshold != .01 or occlusion_aux_weight != 1.:
            raise ValueError("Reliability gate/loss configuration differs from the registered contract")
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(self, clip_actions=False, clip_log_std=True,
                               min_log_std=-20., max_log_std=2., reduction="sum")
        self.modality = modality
        self.spatial = self.uses_spatial_attention()
        self.contact_area_threshold = contact_area_threshold
        self.occlusion_aux_weight = occlusion_aux_weight
        expected = {VISION_KEY: 256, **{key: WINDOW * FEATURE_DIM for key in TACTILE_KEYS},
                    CONTACT_KEY: 4, "proprio_obs": 18}
        if self.spatial:
            expected[SPATIAL_KEY] = VISION_TOKENS * FEATURE_DIM
        for key, dim in expected.items():
            if key not in observation_space.spaces or observation_space.spaces[key].shape != (dim,):
                raise ValueError(f"Reliability observation mismatch: {key}")
        if self.num_actions != 5:
            raise ValueError("Reliability methods retain five actions")
        self.vision_proj = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 256), nn.ELU(), nn.LayerNorm(256))
        self.tactile_grus = nn.ModuleDict({key: nn.GRU(256, 64, num_layers=2, batch_first=True)
                                          for key in TACTILE_KEYS})
        self.tactile_heads = nn.ModuleDict({key: nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 128), nn.ELU())
                                           for key in TACTILE_KEYS})
        self.tactile_proj = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 256), nn.ELU(), nn.LayerNorm(256))
        self.occlusion_head = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 128), nn.ELU(),
                                           nn.Linear(128, 1), nn.Sigmoid())
        # Confidence has no visual/label/privileged inputs. Only its availability
        # mask is supervised by depth; its continuous value is learned by PPO.
        self.touch_confidence = nn.Sequential(nn.Linear(256 + 18 + 4, 64), nn.ELU(), nn.Linear(64, 1), nn.Sigmoid())
        self.gate_bias = nn.Parameter(torch.zeros(1))
        self.gate_slope = nn.Parameter(torch.zeros(1))  # softplus enforces monotonicity in predicted occlusion.
        if self.spatial:
            self.tactile_token_proj = nn.ModuleDict({key: nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 256), nn.ELU())
                                                     for key in TACTILE_KEYS})
            self.sensor_embed = nn.Parameter(torch.zeros(1, 4, 256))
            self.spatial_proj = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 256), nn.ELU())
            self.position_embed = nn.Parameter(torch.zeros(1, 49, 256))
            nn.init.normal_(self.sensor_embed, std=.02)
            nn.init.normal_(self.position_embed, std=.02)
            self.query_norm = nn.LayerNorm(256)
            self.context_norm = nn.LayerNorm(256)
            self.attention = nn.MultiheadAttention(256, 4, dropout=0., batch_first=True)
            self.ff_norm = nn.LayerNorm(256)
            self.ff = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256))
            self.cross_proj = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 256), nn.ELU(), nn.LayerNorm(256))
        self.mlp = mlp(530, mlp_layers)
        self.mu = nn.Linear(64, 5)
        self.log_std_parameter = nn.Parameter(torch.zeros(5))

    def uses_spatial_attention(self):
        return False

    def gate(self, occlusion, tactile, proprio, areas):
        if (areas.ndim != 2 or areas.shape[1] != 4 or not torch.isfinite(areas).all()
                or ((areas < 0) | (areas > 1)).any()):
            raise ValueError("Expected raw depth contact area ratios in [0,1]")
        available = (areas >= self.contact_area_threshold).any(-1, keepdim=True).to(tactile.dtype)
        confidence = available * self.touch_confidence(torch.cat((tactile, proprio, areas), -1))
        alpha = confidence * torch.sigmoid(self.gate_bias + F.softplus(self.gate_slope) * occlusion)
        return alpha, confidence, available

    def compute(self, inputs, role=""):
        obs = observations(inputs["states"], self.observation_space)
        # Explicit action whitelist. Labels and privileged state are never read
        # before mu; eval inference works with auxiliary keys absent entirely.
        vision_raw, proprio, areas = obs[VISION_KEY], obs["proprio_obs"], obs[CONTACT_KEY]
        vision = self.vision_proj(vision_raw)
        latents = []
        for key in TACTILE_KEYS:
            _, hidden = self.tactile_grus[key](obs[key].reshape(-1, WINDOW, FEATURE_DIM))
            latents.append(self.tactile_heads[key](hidden[-1]))
        tactile = self.tactile_proj(torch.cat(latents, -1))
        occlusion = self.occlusion_head(vision_raw)
        alpha, confidence, available = self.gate(occlusion, tactile, proprio, areas)
        diagnostics = {}
        if self.spatial:
            query = self.query_norm(torch.stack([self.tactile_token_proj[key](latent)
                                                 for key, latent in zip(TACTILE_KEYS, latents)], 1) + self.sensor_embed)
            context = self.context_norm(self.spatial_proj(obs[SPATIAL_KEY].reshape(-1, 49, 256)) + self.position_embed)
            attended, weights = self.attention(query, context, context, need_weights=True, average_attn_weights=False)
            # [B,4,256]: visual injection vanishes at fixed alpha=1. No direct
            # visual input enters the residual FFN except this gated attention.
            tokens = query + (1. - alpha[:, None, :]) * attended
            tokens = tokens + self.ff(self.ff_norm(tokens))
            tactile = self.cross_proj(tokens.flatten(1))
            diagnostics["reliability_attention_weights"] = weights.detach()
        # Normalize branches BEFORE scaling. No per-branch normalization after gating.
        fused = torch.cat(((1. - alpha) * vision, alpha * tactile, proprio), -1)
        mu = self.mu(self.mlp(fused))
        aux_loss = mu.new_zeros(())
        if self.training:
            if LABEL_KEY not in obs:
                raise ValueError("Training reliability methods requires occlusion auxiliary labels")
            target = obs[LABEL_KEY]
            if target.shape != occlusion.shape or not torch.isfinite(target).all() or ((target < 0) | (target > 1)).any():
                raise ValueError("Expected raw occlusion auxiliary labels in [0,1]")
            aux_loss = self.occlusion_aux_weight * F.mse_loss(occlusion, target)
        return mu, self.log_std_parameter, {
            "aux_loss": aux_loss, "alpha": alpha.mean(),
            "alpha_values": alpha.detach(), "occlusion_pred_values": occlusion.detach(),
            "alpha_tactile_contact_values": areas.detach(), "tactile_confidence_values": confidence.detach(),
            "aux_metrics": {"occlusion_mse": aux_loss.detach(), "tactile_confidence": confidence.detach().mean(),
                            "depth_contact_available": available.detach().mean(),
                            "visual_weight": (1.-alpha).detach().mean()}, **diagnostics,
        }
