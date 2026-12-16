"""Keep original VTP branches and alpha; concatenate their weighted outputs."""

import torch
from torch import nn
from torch.nn import functional as F

from ...models import PaperActor, observations
from .config import ACTOR_INPUT_DIM


class VTPWeightedConcatActor(PaperActor):
    def __init__(self, observation_space, action_space, device, modality="VTP",
                 mlp_layers=(256, 128, 64), **kwargs):
        if modality != "VTP" or tuple(mlp_layers) != (256, 128, 64):
            raise ValueError("VTP-WeightedConcat requires the registered VTP architecture")
        # Preserve the initialization order of all original shared layers.
        super().__init__(observation_space, action_space, device, modality=modality,
                         mlp_layers=mlp_layers, **kwargs)
        if self.fused_dim != 256 or self.vector_keys != ("proprio_obs",):
            raise ValueError("VTP-WeightedConcat requires 256-D branches and proprio only")
        # Only the first action-head layer changes shape: 274 -> 530 inputs.
        self.mlp[0] = nn.Linear(ACTOR_INPUT_DIM, 256)

    def compute(self, inputs, role=""):
        obs = observations(inputs["states"], self.observation_space)
        batch_size = int(obs[self.proprio_key].shape[0])

        vision_raw = self._flatten_obs(obs, self.vision_key, batch_size)
        vision = self.vision_proj(vision_raw).unsqueeze(1)
        tactile_flat, tactile_tokens = self._encode_tactile_tokens(obs, batch_size)
        tactile = self.tactile_base_proj(tactile_flat)

        sensor_ids = torch.arange(len(self.tactile_keys), device=self.device)
        tactile_tokens = tactile_tokens + self.tactile_sensor_embed(sensor_ids).unsqueeze(0)
        query = self.query_norm(tactile_tokens)
        context = self.context_norm(vision)
        attn_out, _ = self.tactile_visual_attn(query, context, context, need_weights=False)
        tactile_cross_tokens = query + attn_out
        tactile_cross_tokens = tactile_cross_tokens + self.attn_ff(self.attn_ff_norm(tactile_cross_tokens))
        tactile_cross = self.tactile_cross_proj(tactile_cross_tokens.reshape(batch_size, -1))

        occlusion_pred = self.occlusion_head(vision_raw)
        # Labels affect the training loss only; inference accepts no label key.
        occlusion_gt = (self._flatten_obs(obs, self.aux_occlusion_gt_key, batch_size)[:, :1].clamp(0.0, 1.0)
                        if self.training else torch.zeros_like(occlusion_pred))
        tactile_contact = self._flatten_obs(obs, self.aux_tactile_contact_gt_key, batch_size)[:, :4].clamp(0.0, 1.0)
        proprio = self._flatten_obs(obs, self.proprio_key, batch_size)
        alpha = self.alpha_gate(torch.cat([occlusion_pred, tactile_contact, proprio], dim=-1))
        # [B,256] and [B,256] -> [B,512], preserving the branch order.
        tactile_mixed = torch.cat((alpha * tactile, (1.0 - alpha) * tactile_cross), dim=-1)

        vector_features = [self._flatten_obs(obs, key, batch_size) for key in self.vector_keys]
        fused = torch.cat([tactile_mixed, *vector_features], dim=-1) if vector_features else tactile_mixed
        # [B,512] + proprio [B,18] -> action-head input [B,530].
        hidden = self.mlp(fused)
        mu = self.mu(hidden)

        occlusion_loss = F.mse_loss(occlusion_pred, occlusion_gt)
        aux_loss = self.occlusion_aux_weight * occlusion_loss
        return mu, self.log_std_parameter, {
            "aux_loss": aux_loss,
            "aux_reliability_loss": occlusion_loss,
            "alpha": alpha.mean(),
            "alpha_occlusion": occlusion_pred.mean(),
            "alpha_occlusion_gt": occlusion_gt.mean(),
            "alpha_tactile_contact": tactile_contact.mean(),
            "occlusion_pred_values": occlusion_pred.detach(),
            "occlusion_gt_values": occlusion_gt.detach(),
            "alpha_values": alpha.detach(),
            "alpha_tactile_contact_values": tactile_contact.detach(),
        }
