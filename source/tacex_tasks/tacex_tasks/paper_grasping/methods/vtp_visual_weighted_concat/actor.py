"""Replace only the pure-tactile weighted branch with projected global vision."""

import torch
from torch.nn import functional as F

from ...models import observations
from ..vtp_weighted_concat.actor import VTPWeightedConcatActor


class VTPVisualWeightedConcatActor(VTPWeightedConcatActor):
    def __init__(self, observation_space, action_space, device, **kwargs):
        # Construct shared layers in the original order, including the 530-D
        # action head, so all retained tensors match at the same policy seed.
        super().__init__(observation_space, action_space, device, **kwargs)
        del self.tactile_base_proj  # This experiment has no pure-tactile branch.

    def compute(self, inputs, role=""):
        obs = observations(inputs["states"], self.observation_space)
        batch_size = int(obs[self.proprio_key].shape[0])
        vision_raw = self._flatten_obs(obs, self.vision_key, batch_size)
        vision = self.vision_proj(vision_raw)  # [B,256], reused by attention before normalization.
        _, tactile_tokens = self._encode_tactile_tokens(obs, batch_size)

        sensor_ids = torch.arange(len(self.tactile_keys), device=self.device)
        tactile_tokens = tactile_tokens + self.tactile_sensor_embed(sensor_ids).unsqueeze(0)
        query = self.query_norm(tactile_tokens)  # [B,4,256].
        context = self.context_norm(vision.unsqueeze(1))  # [B,1,256], original single global token.
        attn_out, _ = self.tactile_visual_attn(query, context, context, need_weights=False)
        cross_tokens = query + attn_out
        cross_tokens = cross_tokens + self.attn_ff(self.attn_ff_norm(cross_tokens))
        tactile_cross = self.tactile_cross_proj(cross_tokens.reshape(batch_size, -1))

        occlusion_pred = self.occlusion_head(vision_raw)
        occlusion_gt = (self._flatten_obs(obs, self.aux_occlusion_gt_key, batch_size)[:, :1].clamp(0., 1.)
                        if self.training else torch.zeros_like(occlusion_pred))
        contact = self._flatten_obs(obs, self.aux_tactile_contact_gt_key, batch_size)[:, :4].clamp(0., 1.)
        proprio = self._flatten_obs(obs, self.proprio_key, batch_size)
        alpha = self.alpha_gate(torch.cat([occlusion_pred, contact, proprio], dim=-1))

        # [B,256] + [B,256] + [B,18] -> [B,530]. Alpha weights PURE VISION;
        # tactile history still influences Tcross and contact still enters the gate.
        fused = torch.cat([alpha * vision, (1. - alpha) * tactile_cross, proprio], dim=-1)
        mu = self.mu(self.mlp(fused))
        loss = F.mse_loss(occlusion_pred, occlusion_gt)
        return mu, self.log_std_parameter, {
            "aux_loss": self.occlusion_aux_weight * loss,
            "aux_reliability_loss": loss,
            "alpha": alpha.mean(),
            "alpha_occlusion": occlusion_pred.mean(),
            "alpha_occlusion_gt": occlusion_gt.mean(),
            "alpha_tactile_contact": contact.mean(),
            "occlusion_pred_values": occlusion_pred.detach(),
            "occlusion_gt_values": occlusion_gt.detach(),
            "alpha_values": alpha.detach(),
            "alpha_tactile_contact_values": contact.detach(),
        }
