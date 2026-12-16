"""GelFusion with per-head actual Q/K normalization and fixed score scale."""

import torch
import torch.nn.functional as F

from ...models import observations
from ...protocol import TACTILE_KEYS
from ..gelfusion.actor import GelFusionActor
from .config import VISION_KEY, DYNAMIC_KEY, QK_SCALE, QK_EPSILON


class GelFusionQKNormActor(GelFusionActor):
    def __init__(self, observation_space, action_space, device, qk_scale=QK_SCALE,
                 qk_epsilon=QK_EPSILON, **kwargs):
        if qk_scale != QK_SCALE or qk_epsilon != QK_EPSILON:
            raise ValueError("Registered QKNorm comparison fixes scale=2 and epsilon=1e-6")
        # Reuse the baseline modules and their initialization order exactly.
        super().__init__(observation_space, action_space, device, **kwargs)
        self.qk_scale = float(qk_scale)
        self.qk_epsilon = float(qk_epsilon)

    def _attend(self, vision, context):
        """[B,256] visual query and [B,5,256] context -> [B,256] output.

        Normalize AFTER the learned MHA Q/K projections, along each 64-D head.
        Scores are scale*cosine, without another sqrt(head_dim) multiplier.
        V and the output projection retain the original GelFusion computation.
        """
        batch, tokens, embed = context.shape
        heads, head_dim = self.attention.num_heads, self.attention.head_dim
        weight, bias = self.attention.in_proj_weight, self.attention.in_proj_bias
        q = F.linear(vision[:, None], weight[:embed], bias[:embed])
        k = F.linear(context, weight[embed:2 * embed], bias[embed:2 * embed])
        value = F.linear(context, weight[2 * embed:], bias[2 * embed:])
        q = q.reshape(batch, 1, heads, head_dim).transpose(1, 2)        # [B,H,1,D]
        k = k.reshape(batch, tokens, heads, head_dim).transpose(1, 2)  # [B,H,5,D]
        value = value.reshape(batch, tokens, heads, head_dim).transpose(1, 2)
        # Keep normalization/dot products in FP32 even under optional autocast.
        with torch.autocast(device_type=q.device.type, enabled=False):
            q_unit = F.normalize(q.float(), dim=-1, eps=self.qk_epsilon)
            k_unit = F.normalize(k.float(), dim=-1, eps=self.qk_epsilon)
            scores = self.qk_scale * (q_unit @ k_unit.transpose(-2, -1))
            weights = scores.softmax(dim=-1)  # [B,H,1,5], logits in [-2,2]
        attended = (weights.to(value.dtype) @ value).transpose(1, 2).reshape(batch, embed)
        attended = self.attention.out_proj(attended)
        return attended, weights, scores, q, k

    def compute(self, inputs, role=""):
        obs = observations(inputs["states"], self.observation_space)
        vision = self.vision_proj(obs[VISION_KEY])
        tactile = [self.tactile_proj[key](obs[key]) for key in TACTILE_KEYS]
        context = torch.stack((vision, *tactile), dim=1)
        attended, weights, scores, q, k = self._attend(vision, context)
        fused = torch.cat((vision, attended, obs[DYNAMIC_KEY], obs["proprio_obs"]), dim=-1)
        with torch.no_grad():
            entropy = -(weights * weights.clamp_min(1e-12).log()).sum(dim=-1)
            maximum = weights.max(dim=-1).values
            metrics = {
                "qknorm_entropy": entropy.mean(),
                "qknorm_max_weight": maximum.mean(),
                "qknorm_saturation_99": (maximum > .99).float().mean(),
                "qknorm_logit_abs_mean": scores.abs().mean(),
                "qknorm_raw_q_rms": q.float().square().mean().sqrt(),
                "qknorm_raw_k_rms": k.float().square().mean().sqrt(),
            }
            for head in range(self.attention.num_heads):
                metrics[f"qknorm_head_{head}_entropy"] = entropy[:, head].mean()
                metrics[f"qknorm_head_{head}_max_weight"] = maximum[:, head].mean()
        return self.mu(self.mlp(fused)), self.log_std_parameter, {
            "gelfusion_attention_weights": weights.detach(),
            "policy_metrics": metrics,  # Diagnostics only, no auxiliary loss.
        }
