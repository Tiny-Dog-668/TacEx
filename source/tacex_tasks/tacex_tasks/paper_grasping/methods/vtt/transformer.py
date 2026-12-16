"""Independent implementation of the official VTT block/compression structure.

    Reference: YizhouChen7045/Visuo-Tactile-Transformers-for-Manipulation,
    commit 256677fc6b150fd2e01eed95570f3fc50778600e, slac/network/encoder.py.
    Uses linear QKV and FFN ratio 4 as in that code (not the appendix QKV MLP).
"""

import torch
from torch import nn
from torch.nn import functional as F

from .config import FEATURE_DIM, TOKEN_COUNT


class Attention(nn.Module):
    def __init__(self, dim=384, heads=8):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3*dim, bias=False)
        self.proj = nn.Linear(dim,dim)

    def forward(self, x, return_attention=False, *, diagnostic_rows=0):
        batch,tokens,dim = x.shape
        q,k,v = self.qkv(x).reshape(batch,tokens,3,self.heads,dim//self.heads).permute(2,0,3,1,4).unbind(0)
        rows = slice(None) if return_attention else slice(diagnostic_rows) if diagnostic_rows else None
        result,weights = self._attend(q,k,v,rows)
        return self.proj(result.transpose(1,2).reshape(batch,tokens,dim)),weights

    def _attend(self, q, k, v, rows):
        """Projected [batch, heads, tokens, head_dim] -> attended values and optional weights."""
        # SDPA has the same per-head scale, zero dropout and no attention mask.
        result = F.scaled_dot_product_attention(q,k,v,dropout_p=0.)
        weights = None
        if rows is not None:
            with torch.no_grad():
                weights = ((q[rows] @ k[rows].transpose(-2,-1)) * q.shape[-1]**-.5).softmax(-1)
        return result,weights


class Block(nn.Module):
    attention_type = Attention

    def __init__(self, dim=384):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attention = self.attention_type(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim,4*dim),nn.GELU(),nn.Linear(4*dim,dim))

    def forward(self, x, return_attention=False, *, diagnostic_rows=0):
        attended,weights = self.attention(self.norm1(x),return_attention,diagnostic_rows=diagnostic_rows)
        x = x + attended
        return x + self.ffn(self.norm2(x)),weights


class VTTBackbone(nn.Module):
    block_type = Block
    embed_dim = 384

    def __init__(self):
        super().__init__()
        dim = self.embed_dim
        self.vision_projection = nn.Identity() if dim == FEATURE_DIM else nn.Linear(FEATURE_DIM,dim)
        self.tactile_projection = nn.Identity() if dim == FEATURE_DIM else nn.Linear(FEATURE_DIM,dim)
        self.alignment_token = nn.Parameter(torch.empty(1,1,dim))
        self.contact_token = nn.Parameter(torch.empty(1,1,dim))
        self.position = nn.Parameter(torch.empty(1,TOKEN_COUNT,dim))
        for parameter in (self.alignment_token,self.contact_token,self.position):
            nn.init.trunc_normal_(parameter,std=.02)
        self.blocks = nn.ModuleList([self.block_type(dim) for _ in range(6)])
        self.norm = nn.LayerNorm(dim)

    def prepare_tokens(self, vision, tactile):
        batch = vision.shape[0]
        # [B, 55, embed_dim]: alignment, contact, 49 row-major visual positions, 4 sensors.
        return torch.cat((self.alignment_token.expand(batch,-1,-1),
                          self.contact_token.expand(batch,-1,-1),
                          self.vision_projection(vision),self.tactile_projection(tactile)),dim=1) + self.position

    def forward(self, vision, tactile, return_attention=False, *, diagnostic_rows=0):
        x = self.prepare_tokens(vision,tactile)
        weights = None
        for i,block in enumerate(self.blocks):
            last_block = i == len(self.blocks)-1
            x,weights = block(x,return_attention and last_block,
                              diagnostic_rows=diagnostic_rows if last_block else 0)
        return self.norm(x),weights
