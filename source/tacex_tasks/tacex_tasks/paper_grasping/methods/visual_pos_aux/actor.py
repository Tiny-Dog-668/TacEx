"""Original VTP fusions with trainable image encoding and loss-only XY labels."""

from copy import deepcopy
import math

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ...encoders import PairwiseMean
from ...models import PaperActor, observations
from ...protocol import TRAIN_BOUNDS
from ..vtp_weighted_concat.actor import VTPWeightedConcatActor


class VisualPositionMixin:
    def __init__(self, observation_space, action_space, device, *,
                 position_aux_weight=1.0, visual_chunk_size=16,
                 visual_gradient_checkpointing=True, visual_init_seed=42, **kwargs):
        if (not math.isfinite(position_aux_weight) or position_aux_weight < 0
                or not isinstance(visual_chunk_size, int) or visual_chunk_size < 1):
            raise ValueError("Invalid visual position loss weight or chunk size")
        if (observation_space.spaces['third_rgb32'].shape != (3072,)
                or observation_space.spaces['aux_object_xy'].shape != (2,)):
            raise ValueError("VisualPosAux requires RGB32 pixels and a two-dimensional teacher")
        # Construct the original fusion with its original [B,256] visual input.
        # Restore the public pixel space afterward so skrl unflattens rollouts
        # using the external observation contract, not this internal feature space.
        feature_spaces = {k: deepcopy(v) for k, v in observation_space.spaces.items()
                          if k not in ('third_rgb32', 'aux_object_xy')}
        feature_spaces['third_resnet'] = gym.spaces.Box(-np.inf, np.inf, (256,), np.float32)
        super().__init__(gym.spaces.Dict(feature_spaces), action_space, device, **kwargs)
        self.observation_space = observation_space
        self.num_observations = sum(int(np.prod(v.shape)) for v in observation_space.spaces.values())
        self.position_aux_weight = float(position_aux_weight)
        self.visual_chunk_size = visual_chunk_size
        self.visual_gradient_checkpointing = bool(visual_gradient_checkpointing)
        from torchvision.models import resnet18
        # No download in Actor construction. runtime initializes these weights
        # from the validated environment artifact before collection/loading.
        # Isolate new modules from the original fusion's initialization RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(visual_init_seed)
            backbone = resnet18(weights=None)
            self.vision_encoder = nn.Sequential(*list(backbone.children())[:-1], nn.Flatten(), PairwiseMean())
            self.position_head = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 128),
                                               nn.ELU(), nn.Linear(128, 2))
        self.register_buffer('vision_mean', torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1))
        self.register_buffer('vision_std', torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1))
        x0, x1, y0, y1 = TRAIN_BOUNDS
        self.register_buffer('position_center', torch.tensor([(x0+x1)/2, (y0+y1)/2]))
        self.register_buffer('position_scale', torch.tensor([(x1-x0)/2, (y1-y0)/2]))
        self.train(self.training)

    def train(self, mode=True):
        result = super().train(mode)
        # Train convolution/BN affine parameters, but keep pretrained BN running
        # statistics fixed. Collection and minibatch updates must use the same
        # deterministic image transform, independent of minibatch composition.
        if hasattr(self, 'vision_encoder'):
            for module in self.vision_encoder.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        return result

    @torch.no_grad()
    def initialize_visual_encoder(self, encoders):
        if encoders.vision is None:
            raise ValueError("VisualPosAux needs the saved VTP visual initialization")
        self.vision_encoder.load_state_dict(encoders.vision.state_dict(), strict=True)
        self.vision_mean.copy_(encoders.mean)
        self.vision_std.copy_(encoders.std)
        self.vision_encoder.requires_grad_(True)
        self.train(self.training)

    def _encode_chunk(self, rgb32):
        # [B,3,32,32] -> [B,3,224,224] -> [B,256]. Upsampling stays inside
        # checkpoint recomputation, avoiding stored 224x224 tensors per chunk.
        image = F.interpolate(rgb32, (224, 224), mode='bilinear', align_corners=False)
        return self.vision_encoder((image - self.vision_mean) / self.vision_std)

    def encode_vision(self, pixels):
        rgb32 = pixels.reshape(-1, 3, 32, 32)
        chunks = []
        for image in rgb32.split(self.visual_chunk_size):
            if self.training and torch.is_grad_enabled() and self.visual_gradient_checkpointing:
                chunks.append(checkpoint(self._encode_chunk, image, use_reentrant=False,
                                         preserve_rng_state=False))
            else:
                chunks.append(self._encode_chunk(image))
        return torch.cat(chunks, dim=0)

    def compute(self, inputs, role=''):
        obs = observations(inputs['states'], self.observation_space)
        vision = self.encode_vision(obs['third_rgb32'])
        # Neither critic states nor auxiliary XY labels can enter this path.
        allowed = {k: obs[k] for k in (*self.tactile_keys, self.proprio_key,
                                        self.aux_tactile_contact_gt_key)}
        allowed[self.vision_key] = vision
        allowed[self.aux_occlusion_gt_key] = (obs[self.aux_occlusion_gt_key] if self.training
                                               else torch.zeros_like(vision[:, :1]))
        mu, log_std, outputs = super().compute({'states': allowed}, role)
        normalized_prediction = self.position_head(vision)
        predicted_xy = normalized_prediction * self.position_scale + self.position_center
        if self.training:
            target_xy = obs['aux_object_xy'].detach()
            target = (target_xy - self.position_center) / self.position_scale
            # Do not clamp: the object may move outside its reset rectangle.
            position_loss = F.mse_loss(normalized_prediction, target)
            error_mm = (predicted_xy.detach() - target_xy).abs() * 1000
            outputs['aux_metrics'] = {
                'visual_position_loss': position_loss.detach(),
                'visual_position_x_mae_mm': error_mm[:, 0].mean(),
                'visual_position_y_mae_mm': error_mm[:, 1].mean(),
                'visual_position_l2_mm': torch.linalg.vector_norm(error_mm, dim=-1).mean(),
            }
        else:
            position_loss = vision.new_zeros(())
        outputs['aux_loss'] = outputs['aux_loss'] + self.position_aux_weight * position_loss
        outputs['position_xy_pred'] = predicted_xy.detach()
        return mu, log_std, outputs


class VTPVisualPosAuxActor(VisualPositionMixin, PaperActor):
    """alpha*T+(1-alpha)*Tcross; 274-D action-head input."""


class VTPWeightedConcatVisualPosAuxActor(VisualPositionMixin, VTPWeightedConcatActor):
    """concat(alpha*T,(1-alpha)*Tcross); 530-D action-head input."""
