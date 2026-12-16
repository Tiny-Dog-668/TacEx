"""Control-step caching of spatial tokens and sensor-derived auxiliary targets."""

import torch

from ...protocol import SENSORS, TACTILE_KEYS
from .config import (VISION_KEY, CONTACT_KEY, TIME_KEY, VISION_TOKENS,
                     FEATURE_DIM, TIME_MODULUS)


@torch.no_grad()
def measured_contact(env):
    """Current depth measurement only, in mm; never object/collision ground truth.

    Matches the Visuotactile-RL contact definition but supplies supervision,
    rather than an inference-time gate. No method-specific sensor is created.
    """
    depth_maps, surfaces, thicknesses = [], [], []
    for name in SENSORS:
        sensor = getattr(env, f"gsmini_{name}")
        depth = sensor.data.output.get("height_map")
        width, height = sensor.cfg.sensor_camera_cfg.resolution
        if (depth is None or depth.shape != (env.num_envs, height, width)
                or not depth.is_floating_point() or not torch.isfinite(depth).all() or (depth <= 0).any()):
            raise ValueError(f"VTT requires finite positive tactile height_map in mm for {name}")
        depth_maps.append(depth)
        optical = sensor.cfg.optical_sim_cfg
        thicknesses.append(float(optical.gelpad_height) * 1000.)
        surfaces.append((float(optical.gelpad_to_camera_min_distance) + float(optical.gelpad_height)) * 1000.)
    depth = torch.stack(depth_maps, dim=1)  # [N,4,H,W], already mm in GelSightSensor
    surface = torch.as_tensor(surfaces, device=depth.device, dtype=depth.dtype)
    gel = torch.as_tensor(thicknesses, device=depth.device, dtype=depth.dtype)
    threshold = float(env.cfg.vtt_indentation_threshold_mm)
    area = float(env.cfg.vtt_contact_area_threshold)
    import math
    if (not math.isfinite(threshold) or threshold < 0 or not math.isfinite(area) or not 0 < area <= 1
            or not torch.isfinite(surface).all() or not torch.isfinite(gel).all()
            or (gel <= threshold).any() or (surface <= gel).any()):
        raise ValueError("Invalid VTT contact measurement configuration")
    indentation = torch.minimum((surface[None,:,None,None] - depth).clamp_min(0), gel[None,:,None,None])
    ratios = (indentation > threshold).float().mean(dim=(-1,-2))
    return (ratios >= area).any(dim=1, keepdim=True).float()


class VTTObservations:
    def __init__(self, num_envs, device):
        self.num_envs = num_envs
        self.values = torch.zeros((num_envs,4,FEATURE_DIM), device=device)
        self.vision_values = torch.zeros((num_envs,VISION_TOKENS,FEATURE_DIM), device=device)
        self.contact = torch.zeros((num_envs,1), device=device)
        self.time = torch.zeros((num_envs,1), device=device)
        self.pending = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.last_step = torch.full((num_envs,), -1, dtype=torch.long, device=device)

    def reset(self, env_ids):
        self.values[env_ids] = 0
        self.vision_values[env_ids] = 0
        self.contact[env_ids] = 0
        self.time[env_ids] = 0
        self.pending[env_ids] = True
        self.last_step[env_ids] = -1

    @torch.no_grad()
    def update(self, vision, tactile, images, step, *, contact):
        if vision.shape != (self.num_envs,VISION_TOKENS,FEATURE_DIM) or tactile.shape != self.values.shape:
            raise ValueError("VTT spatial/tactile feature shape mismatch")
        if (contact.shape != (self.num_envs,1) or not torch.isfinite(contact).all()
                or not ((contact == 0) | (contact == 1)).all()):
            raise ValueError("VTT needs measured binary contact labels")
        update = self.pending | (self.last_step != step)
        self.vision_values[update] = vision[update]
        self.values[update] = tactile[update]
        self.contact[update] = contact[update]
        self.time[update] = int(step) % TIME_MODULUS
        self.last_step[update] = step
        self.pending[update] = False
        return {VISION_KEY: self.vision_values.reshape(self.num_envs,-1).clone(),
                **{key:self.values[:,i].clone() for i,key in enumerate(TACTILE_KEYS)},
                CONTACT_KEY:self.contact.clone(), TIME_KEY:self.time.clone()}
