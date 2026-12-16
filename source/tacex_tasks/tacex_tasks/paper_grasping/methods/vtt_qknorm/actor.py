"""VTT with per-head normalization of the projected Q/K tensors."""

import torch
from torch.nn import functional as F

from ..vtt.actor import VTTActor
from ..vtt.transformer import Attention, Block, VTTBackbone
from .config import QK_EPSILON, QK_SCALE


class QKNormAttention(Attention):
    def _attend(self, q, k, v, rows):
        # q/k/v: [batch, heads, 55, head_dim]. Normalize the actual per-head
        # projections in FP32 and keep the original value and output paths.
        with torch.autocast(device_type=q.device.type, enabled=False):
            q_unit = F.normalize(q.float(), dim=-1, eps=QK_EPSILON).to(v.dtype)
            k_unit = F.normalize(k.float(), dim=-1, eps=QK_EPSILON).to(v.dtype)
        result = F.scaled_dot_product_attention(q_unit, k_unit, v, dropout_p=0.0, scale=QK_SCALE)
        weights = None
        if rows is not None:
            with torch.no_grad(), torch.autocast(device_type=q.device.type, enabled=False):
                scores = QK_SCALE * (q_unit[rows].float() @ k_unit[rows].float().transpose(-2, -1))
                weights = scores.softmax(dim=-1)
        return result, weights


class QKNormBlock(Block):
    attention_type = QKNormAttention


class QKNormBackbone(VTTBackbone):
    block_type = QKNormBlock


class VTTQKNormActor(VTTActor):
    backbone_type = QKNormBackbone

    def __init__(self, observation_space, action_space, device, qk_scale=QK_SCALE,
                 qk_epsilon=QK_EPSILON, **kwargs):
        if qk_scale != QK_SCALE or qk_epsilon != QK_EPSILON:
            raise ValueError("Registered VTT-QKNorm comparison fixes scale=2 and epsilon=1e-6")
        super().__init__(observation_space, action_space, device, **kwargs)

    def _fuse(self, vision, touch, return_attention, learning):
        # Diagnostic weights only for the last block and up to four samples in
        # an update minibatch. SDPA still attends over every token and sample.
        diagnostic_rows = 4 if learning else 0
        tokens, weights = self.backbone(vision, touch, return_attention, diagnostic_rows=diagnostic_rows)
        extra = {"vtt_attention_weights": weights} if return_attention else {}
        if learning:
            sampled = weights[:diagnostic_rows]
            maximum = sampled.amax(dim=-1)
            entropy = -(sampled * sampled.clamp_min(1e-12).log()).sum(dim=-1)
            extra["policy_metrics"] = {
                "qknorm_entropy": entropy.mean(),
                "qknorm_max_weight": maximum.amax(),
                "qknorm_saturation_99": (maximum > 0.99).float().mean(),
            }
        return tokens, extra


class QKNormDim256Backbone(QKNormBackbone):
    embed_dim = 256


class VTTQKNormDim256Actor(VTTQKNormActor):
    backbone_type = QKNormDim256Backbone
