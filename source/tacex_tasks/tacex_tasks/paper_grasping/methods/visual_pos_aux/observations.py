"""Current visual pixels plus the unchanged frozen tactile feature history."""

import torch
from torch.nn import functional as F
from ...state import TactileHistory
from ...protocol import TACTILE_KEYS


@torch.no_grad()
def encode_inputs(encoders, rgb, tactile, vision_profile):
    if vision_profile != "Downsample32":
        raise ValueError("VisualPosAux expects Downsample32")
    # Split the original 224->32->224 chain at the rollout boundary. Store
    # float pixels (no uint8 re-quantization) and perform 32->224 in the Actor.
    rgb32 = F.interpolate(rgb, (32, 32), mode="bilinear", align_corners=False)
    encoders.eval()
    features = encoders.tactile(tactile.flatten(0, 1)).reshape(rgb.shape[0], 4, 256)
    return rgb32, features


@torch.no_grad()
def position_labels(env):
    # World -> environment-local world axes, meters; NEVER absolute lane XY.
    # Labels correspond to current observations, not the planned/reset position.
    if env.cfg.evaluation:
        return torch.zeros((env.num_envs, 2), device=env.device)
    return (env._can.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]).clone()


class VisualPositionObservations(TactileHistory):
    @torch.no_grad()
    def update(self, vision, features, images, step, *, contact_ratios):
        history = super().update(features, step)
        if vision.shape != (self.values.shape[0], 3, 32, 32):
            raise ValueError("VisualPosAux expects [N,3,32,32] pixels")
        return {"third_rgb32": vision.flatten(1).clone(),
                "tactile_contact_ratio": contact_ratios.clone(),
                **{k: history[:, i].flatten(1).clone() for i, k in enumerate(TACTILE_KEYS)}}
