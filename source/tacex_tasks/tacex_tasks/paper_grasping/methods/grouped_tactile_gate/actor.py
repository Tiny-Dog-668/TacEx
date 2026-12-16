"""Two tactile self-attention groups; complementary weights with group contact masks.

Main fusion uses running-standardized features only: no LayerNorm, extra group
compression or FFN. Vision and proprioception bypass all tactile weights.
"""

import torch
from torch import nn
from torch.nn import functional as F
from skrl.models.torch import Model, GaussianMixin

from ...models import observations, mlp
from ...protocol import TACTILE_KEYS
from .config import VISION_KEY, CONTACT_KEY, LABEL_KEY, FEATURE_DIM, NUM_HEADS, ACTOR_INPUT_DIM


class GroupedTactileGateActor(GaussianMixin, Model):
    def __init__(self, observation_space, action_space, device, modality="VTP", fused_dim=256,
                 num_heads=4, dropout=0., occlusion_hidden_dim=128, gate_hidden_dim=64,
                 contact_area_threshold=.01, occlusion_aux_weight=1., mlp_layers=(256, 128, 64)):
        if (modality != "VTP" or (fused_dim, num_heads, dropout, occlusion_hidden_dim, gate_hidden_dim)
                != (FEATURE_DIM, NUM_HEADS, 0., 128, 64) or tuple(mlp_layers) != (256, 128, 64)
                or contact_area_threshold != .01 or occlusion_aux_weight != 1.):
            raise ValueError("Grouped tactile architecture differs from its registered contract")
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(self, clip_actions=False, clip_log_std=True,
                               min_log_std=-20., max_log_std=2., reduction="sum")
        for key, dim in {VISION_KEY: FEATURE_DIM, **{k: FEATURE_DIM for k in TACTILE_KEYS},
                         "proprio_obs": 18, CONTACT_KEY: 4}.items():
            if key not in observation_space.spaces or observation_space.spaces[key].shape != (dim,):
                raise ValueError(f"Grouped tactile observation mismatch: {key}")
        if self.num_actions != 5:
            raise ValueError("Grouped tactile paper tasks retain five actions")
        self.modality = modality
        self.contact_area_threshold = contact_area_threshold
        self.occlusion_aux_weight = occlusion_aux_weight
        # Fixed identities: left, right, left_down, right_down; learned embeddings.
        self.sensor_embedding = nn.Parameter(torch.zeros(1, 4, FEATURE_DIM))
        nn.init.normal_(self.sensor_embedding, std=.02)
        self.down_attention = nn.MultiheadAttention(FEATURE_DIM, NUM_HEADS, dropout=0., batch_first=True)
        self.inner_attention = nn.MultiheadAttention(FEATURE_DIM, NUM_HEADS, dropout=0., batch_first=True)
        self.occlusion_head = nn.Sequential(nn.Linear(FEATURE_DIM, 128), nn.ELU(), nn.Linear(128, 1), nn.Sigmoid())
        self.alpha_gate = nn.Sequential(nn.Linear(1 + 18 + 4, 64), nn.ELU(), nn.Linear(64, 1), nn.Sigmoid())
        self.mlp = mlp(ACTOR_INPUT_DIM, mlp_layers)
        self.mu = nn.Linear(64, self.num_actions)
        self.log_std_parameter = nn.Parameter(torch.zeros(self.num_actions))

    def encode_groups(self, obs, return_attention=False):
        # Four current sensor features [B,4,256]; each group retains two tokens.
        tokens = torch.stack([obs[key] for key in TACTILE_KEYS], dim=1) + self.sensor_embedding
        inner, down = tokens[:, :2], tokens[:, 2:]
        down_out, down_weights = self.down_attention(down, down, down, need_weights=return_attention,
                                                     average_attn_weights=False)
        inner_out, inner_weights = self.inner_attention(inner, inner, inner, need_weights=return_attention,
                                                         average_attn_weights=False)
        # [B,2,256] -> [B,512], left/right order preserved within each group.
        t1, t2 = (down + down_out).flatten(1), (inner + inner_out).flatten(1)
        diagnostics = {}
        if return_attention:
            diagnostics = {"grouped_down_attention_weights": down_weights.detach(),
                           "grouped_inner_attention_weights": inner_weights.detach()}
        return t1, t2, diagnostics

    def gate(self, occlusion, proprio, areas):
        if (areas.ndim != 2 or areas.shape[1] != 4 or not torch.isfinite(areas).all()
                or ((areas < 0) | (areas > 1)).any()):
            raise ValueError("Expected raw grouped contact area ratios in [0,1]")
        # Contact indices follow the observation order left/right/left_down/right_down.
        inner_contact = (areas[:, :2] >= self.contact_area_threshold).any(-1, keepdim=True).to(proprio.dtype)
        down_contact = (areas[:, 2:] >= self.contact_area_threshold).any(-1, keepdim=True).to(proprio.dtype)
        alpha = self.alpha_gate(torch.cat((occlusion, proprio, areas), dim=-1))  # [B,23] -> [B,1]
        # Group masks are applied AFTER attention/residual, without redistribution.
        return alpha, down_contact * alpha, inner_contact * (1. - alpha), down_contact, inner_contact

    def compute(self, inputs, role=""):
        obs = observations(inputs["states"], self.observation_space)
        vision, proprio, areas = obs[VISION_KEY], obs["proprio_obs"], obs[CONTACT_KEY]
        t1, t2, diagnostics = self.encode_groups(obs, inputs.get("return_attention", False))
        occlusion = self.occlusion_head(vision)
        alpha, down_weight, inner_weight, down_contact, inner_contact = self.gate(occlusion, proprio, areas)
        # Four blocks [B,256], [B,512], [B,512], [B,18] -> [B,1298] -> [B,5].
        fused = torch.cat((vision, down_weight * t1, inner_weight * t2, proprio), dim=-1)
        mean = self.mu(self.mlp(fused))
        learning = self.training and torch.is_grad_enabled()
        auxiliary = mean.new_zeros(())
        metrics = {}
        if learning:
            if LABEL_KEY not in obs:
                raise ValueError("Training grouped tactile gating requires occlusion auxiliary labels")
            target = obs[LABEL_KEY]
            if (target.shape != occlusion.shape or not torch.isfinite(target).all()
                    or ((target < 0) | (target > 1)).any()):
                raise ValueError("Expected grouped occlusion auxiliary labels in [0,1]")
            auxiliary = self.occlusion_aux_weight * F.mse_loss(occlusion, target)
            metrics["grouped_occlusion_mse"] = auxiliary.detach()
        return mean, self.log_std_parameter, {
            "aux_loss": auxiliary, "aux_metrics": metrics,
            "policy_metrics": {"grouped_alpha": alpha.detach().mean(),
                               "grouped_down_weight": down_weight.detach().mean(),
                               "grouped_inner_weight": inner_weight.detach().mean(),
                               "grouped_down_contact": down_contact.detach().mean(),
                               "grouped_inner_contact": inner_contact.detach().mean(),
                               "grouped_occlusion_pred": occlusion.detach().mean()},
            "grouped_alpha_values": alpha.detach(), "grouped_down_weight_values": down_weight.detach(),
            "grouped_inner_weight_values": inner_weight.detach(),
            "grouped_down_contact_values": down_contact.detach(), "grouped_inner_contact_values": inner_contact.detach(),
            "grouped_contact_ratio_values": areas.detach(), "grouped_occlusion_pred_values": occlusion.detach(),
            **diagnostics,
        }
