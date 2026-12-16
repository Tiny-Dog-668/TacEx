"""Four independent heads supervising the exact 256 features consumed by VTP."""

import torch
from torch import nn
from torch.nn import functional as F

SEED = 43
TARGETS = ['area', 'center', 'depth', 'map']


def spatial_cnn(pool_size=4):
    """Match A1 (128 pooled values) or B1 (2048), both projecting to 256."""
    if pool_size not in (1, 4):
        raise ValueError('Expected 1x1 or 4x4 pooling')
    # A private CPU stream keeps B1 and B2 paired without advancing PPO's RNG.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        return nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((pool_size, pool_size)), nn.Flatten(),
            nn.Linear(128 * pool_size**2, 256), nn.ReLU())


class TouchModel(nn.Module):
    def __init__(self, pool_size=4):
        super().__init__()
        self.cnn = spatial_cnn(pool_size)
        self.heads = nn.ModuleDict({k: nn.Linear(256, d) for k, d in zip(TARGETS, (1, 2, 1, 192))})

    def forward(self, rgb):
        features = self.cnn(rgb)
        return {k: (head(features).tanh() if k == 'center' else head(features).sigmoid())
                for k, head in self.heads.items()}


def loss_and_metrics(pred, batch, weights):
    """Batch means except for center, which is normalized over valid contacts only."""
    contact = (batch['area'] > 0).float()
    n = contact.sum().clamp_min(1)
    area = F.smooth_l1_loss(pred['area'], batch['area'])
    center = (F.smooth_l1_loss(pred['center'], batch['center'], reduction='none') * contact).sum() / (2*n)
    depth = F.smooth_l1_loss(pred['depth'], batch['depth'])
    mask, target = pred['map'], batch['map']
    dice = (2*(mask*target).sum(1)+1e-6) / (mask.sum(1)+target.sum(1)+1e-6)
    shape = F.binary_cross_entropy(mask, target) + 1-dice.mean()
    loss = sum(w*l for w, l in zip(weights, (area, center, depth, shape)))
    with torch.no_grad():
        pixel_offset = (pred['center'] - batch['center']) * mask.new_tensor([63.5, 47.5])
        a, b = mask >= .5, target >= .5
        intersection = (a & b).sum(1)
        union = (a | b).sum(1)
        metrics = dict(center_loss=center.detach(), area_mae=(pred['area']-batch['area']).abs().mean(),
                       center_px=(pixel_offset.norm(dim=1)*contact[:, 0]).sum()/n,
                       depth_mae_mm=((pred['depth']-batch['depth']).abs()*batch['height_mm']).mean(),
                       iou=((intersection+1e-6)/(union+1e-6)).mean(),
                       dice=((2*intersection+1e-6)/(union+intersection+1e-6)).mean())
    return loss, metrics
