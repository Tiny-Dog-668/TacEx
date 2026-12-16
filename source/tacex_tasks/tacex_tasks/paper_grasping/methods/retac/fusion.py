"""ReTac-ACT Sec. III-C equations (1)-(3), preserving both token sequences."""

import torch
from torch import nn

from .config import EMBED_DIM, NUM_HEADS, GATE_HIDDEN_DIMS


class ReciprocalFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual_to_touch = nn.MultiheadAttention(EMBED_DIM, NUM_HEADS, dropout=0., batch_first=True)
        self.touch_to_visual = nn.MultiheadAttention(EMBED_DIM, NUM_HEADS, dropout=0., batch_first=True)
        self.visual_norm = nn.LayerNorm(EMBED_DIM)
        self.touch_norm = nn.LayerNorm(EMBED_DIM)
        h1, h2 = GATE_HIDDEN_DIMS
        self.state_gate = nn.Sequential(nn.Linear(18, h1), nn.ReLU(), nn.Linear(h1, h2),
                                        nn.ReLU(), nn.Linear(h2, 1))
        self.tau_g = nn.Parameter(torch.tensor(1.))

    def gate(self, proprio):
        # [B,18] -> [B,1]; only proprioception drives the gate (paper Eq. 2).
        return torch.sigmoid(self.state_gate(proprio) / self.tau_g.clamp_min(.1))

    @staticmethod
    def reciprocal(vision, touch, visual_enhanced, touch_enhanced, alpha):
        # alpha [B,1] broadcasts over unequal sequence lengths Nv and Nt.
        weight = alpha[:, None, :]
        return ((1. - weight) * vision + weight * visual_enhanced,
                weight * touch + (1. - weight) * touch_enhanced)

    def forward(self, vision, touch, proprio, return_attention=False):
        # V [B,Nv,512], T [B,Nt,512]. Both attentions read the ORIGINAL
        # V and T; running them sequentially on enhanced tokens changes Eq. 1.
        vt, vw = self.visual_to_touch(vision, touch, touch, need_weights=return_attention,
                                      average_attn_weights=False)
        tv, tw = self.touch_to_visual(touch, vision, vision, need_weights=return_attention,
                                      average_attn_weights=False)
        visual_enhanced = self.visual_norm(vision + vt)
        touch_enhanced = self.touch_norm(touch + tv)
        alpha = self.gate(proprio)
        visual_star, touch_star = self.reciprocal(vision, touch, visual_enhanced, touch_enhanced, alpha)
        diagnostics = {"retac_alpha_values": alpha.detach(), "retac_temperature": self.tau_g.clamp_min(.1).detach()}
        if return_attention:
            diagnostics.update(retac_visual_to_touch_attention=vw.detach(), retac_touch_to_visual_attention=tw.detach())
        return visual_star, touch_star, diagnostics
