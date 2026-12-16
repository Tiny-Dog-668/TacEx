"""ImageNet ResNet18 with separate XY and geometric occlusion objectives."""

import torch
from torch import nn
from torch.nn import functional as F

from ..encoders import SelectiveEncoders
from ..protocol import TRAIN_BOUNDS


class PositionOcclusionModel(nn.Module):
    def __init__(self, initialization_artifact):
        super().__init__()
        initialization = SelectiveEncoders('VTP', artifact=initialization_artifact)
        self.vision = initialization.vision
        self.vision.requires_grad_(True)
        self.register_buffer('mean', initialization.mean.clone())
        self.register_buffer('std', initialization.std.clone())
        self.xy_head = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 2))
        self.occlusion_head = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 128), nn.ELU(),
                                            nn.Linear(128, 1), nn.Sigmoid())
        x0, x1, y0, y1 = TRAIN_BOUNDS
        self.register_buffer('center', torch.tensor([(x0+x1)/2, (y0+y1)/2]))
        self.register_buffer('scale', torch.tensor([(x1-x0)/2, (y1-y0)/2]))
        self.train()

    def train(self, mode=True):
        result = super().train(mode)
        for layer in self.vision.modules():
            if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                layer.eval()
        return result

    def forward(self, rgb32):
        # [B,3,32,32] -> [B,3,224,224] -> [B,256] -> [B,2] and [B,1].
        rgb = F.interpolate(rgb32, (224, 224), mode='bilinear', align_corners=False)
        features = self.vision((rgb-self.mean)/self.std)
        return self.xy_head(features), self.occlusion_head(features)

    def objectives(self, rgb, xy, occlusion):
        xy_prediction, occ_prediction = self(rgb)
        # Environment-local XY in meters, normalized by the training rectangle.
        target = (xy-self.center)/self.scale
        xy_loss = F.mse_loss(xy_prediction, target)
        occ_loss = F.mse_loss(occ_prediction, occlusion)
        error = (xy_prediction*self.scale+self.center-xy).detach()
        return xy_loss, occ_loss, {
            'xy_mse': xy_loss.detach(), 'occlusion_mse': occ_loss.detach(),
            'x_mae_mm': error[:, 0].abs().mean()*1000,
            'y_mae_mm': error[:, 1].abs().mean()*1000,
            'xy_l2_mm': error.norm(dim=-1).mean()*1000,
            'occlusion_mae': (occ_prediction-occlusion).detach().abs().mean(),
        }
