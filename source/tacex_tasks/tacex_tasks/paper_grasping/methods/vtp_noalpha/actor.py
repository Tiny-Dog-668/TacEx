"""Keep both original VTP branches; sum with weights 1 and 1."""

import torch
from torch.nn import functional as F

from ...models import PaperActor, observations


class VTPNoAlphaActor(PaperActor):
    def __init__(self, observation_space, action_space, device, modality="VTP", **kwargs):
        if modality != "VTP":
            raise ValueError("VTP-NoAlpha requires VTP observations")
        # Construct in the original order to preserve shared-layer initialization.
        super().__init__(observation_space, action_space, device, modality=modality, **kwargs)
        del self.alpha_gate

    def compute(self, inputs, role=""):
        obs = observations(inputs["states"], self.observation_space)
        n = obs[self.proprio_key].shape[0]
        vision_raw = self._flatten_obs(obs, self.vision_key, n)
        vision = self.vision_proj(vision_raw).unsqueeze(1)
        tactile_flat, tokens = self._encode_tactile_tokens(obs, n)
        tactile = self.tactile_base_proj(tactile_flat)
        ids = torch.arange(len(self.tactile_keys), device=self.device)
        query = self.query_norm(tokens + self.tactile_sensor_embed(ids).unsqueeze(0))
        context = self.context_norm(vision)
        attended, _ = self.tactile_visual_attn(query, context, context, need_weights=False)
        cross_tokens = query + attended
        cross_tokens = cross_tokens + self.attn_ff(self.attn_ff_norm(cross_tokens))
        tactile_cross = self.tactile_cross_proj(cross_tokens.reshape(n, -1))
        # [B,256] + [B,256] -> [B,256]; no averaging and no learned gate.
        mixed = tactile + tactile_cross
        vectors = [self._flatten_obs(obs, key, n) for key in self.vector_keys]
        fused = torch.cat([mixed, *vectors], dim=-1)  # [B,256+18] -> [B,274]
        mean = self.mu(self.mlp(fused))
        # Keep the original auxiliary objective, but predictions no longer affect
        # actions. Labels are read only during training, never for action fusion.
        occlusion = self.occlusion_head(vision_raw)
        loss = mean.new_zeros(())
        if self.training:
            target = self._flatten_obs(obs, self.aux_occlusion_gt_key, n)[:, :1].clamp(0., 1.)
            loss = self.occlusion_aux_weight * F.mse_loss(occlusion, target)
        return mean, self.log_std_parameter, {"aux_loss": loss,
            "aux_reliability_loss": loss, "occlusion_pred_values": occlusion.detach()}
