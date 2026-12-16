"""Three-frame frozen features and current-frame, sensor-depth contact gating."""

import math

import torch

from ...protocol import SENSORS, TACTILE_KEYS
from .config import (VISION_KEY, GATE_KEY, WINDOW, FEATURE_DIM,
                     INDENTATION_THRESHOLD_MM, CONTACT_AREA_THRESHOLD)


def depth_inputs(env):
    """Read the existing height_map [N,H,W] in millimetres, without extra cameras.

    Taxim uses surface = camera-to-case minimum distance + gel thickness.
    These are sensor configuration values, not object/contact ground truth.
    """
    maps, surfaces, thicknesses = [], [], []
    for name in SENSORS:
        sensor = getattr(env, f"gsmini_{name}")
        value = sensor.data.output.get("height_map")
        width, height = sensor.cfg.sensor_camera_cfg.resolution
        if value is None or value.shape != (env.num_envs, height, width):
            raise ValueError(f"Missing/invalid tactile height_map for {name}; expected millimetres [N,H,W]")
        maps.append(value)
        optical = sensor.cfg.optical_sim_cfg
        thicknesses.append(float(optical.gelpad_height) * 1000.)
        surfaces.append((float(optical.gelpad_to_camera_min_distance) + float(optical.gelpad_height)) * 1000.)
    return dict(depth_mm=torch.stack(maps, dim=1), surface_mm=surfaces, gel_mm=thicknesses,
                indentation_threshold_mm=env.cfg.visuotactile_indentation_threshold_mm,
                area_threshold=env.cfg.visuotactile_contact_area_threshold)


@torch.no_grad()
def contact_gate(depth_mm, surface_mm, gel_mm,
                 indentation_threshold_mm=INDENTATION_THRESHOLD_MM,
                 area_threshold=CONTACT_AREA_THRESHOLD):
    """[N,4,H,W] measured depth -> gate [N,1] and four contact-area ratios.

    A pixel counts only when its indentation is strictly above the threshold.
    One sensor with area >= threshold opens the single whole-tactile-path gate.
    """
    if (not isinstance(depth_mm, torch.Tensor) or depth_mm.ndim != 4
            or depth_mm.shape[1] != len(SENSORS) or min(depth_mm.shape) < 1
            or not depth_mm.is_floating_point()):
        raise ValueError("Expected floating tactile depth in millimetres [N,4,H,W]")
    if not torch.isfinite(depth_mm).all() or (depth_mm <= 0).any():
        raise ValueError("Tactile depth must be finite and positive; no fallback contact signal is allowed")
    if (not math.isfinite(indentation_threshold_mm) or indentation_threshold_mm < 0
            or not math.isfinite(area_threshold) or not 0 < area_threshold <= 1):
        raise ValueError("Invalid tactile contact thresholds")
    surface = torch.as_tensor(surface_mm, dtype=depth_mm.dtype, device=depth_mm.device)
    gel = torch.as_tensor(gel_mm, dtype=depth_mm.dtype, device=depth_mm.device)
    if (surface.shape != (4,) or gel.shape != (4,) or not torch.isfinite(surface).all()
            or not torch.isfinite(gel).all() or (gel <= indentation_threshold_mm).any()
            or (surface <= gel).any()):
        raise ValueError("Invalid per-sensor surface distance/gel thickness in millimetres")
    indentation = torch.minimum((surface[None, :, None, None] - depth_mm).clamp_min(0),
                                gel[None, :, None, None])
    ratios = (indentation > indentation_threshold_mm).float().mean(dim=(-1, -2))
    return (ratios >= area_threshold).any(dim=1, keepdim=True).float(), ratios


class VisuotactileRLObservations:
    def __init__(self, num_envs, device):
        self.num_envs = num_envs
        self.values = torch.zeros((num_envs, 4, WINDOW, FEATURE_DIM), device=device)
        self.vision_values = torch.zeros((num_envs, WINDOW, FEATURE_DIM), device=device)
        self.gate = torch.zeros((num_envs, 1), device=device)
        self.contact_ratios = torch.zeros((num_envs, 4), device=device)  # diagnostics only
        self.pending = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.last_step = torch.full((num_envs,), -1, dtype=torch.long, device=device)

    def reset(self, env_ids):
        self.values[env_ids] = 0
        self.vision_values[env_ids] = 0
        self.gate[env_ids] = 0
        self.contact_ratios[env_ids] = 0
        self.pending[env_ids] = True
        self.last_step[env_ids] = -1

    @torch.no_grad()
    def update(self, vision, tactile, images, step, **depth):
        """Frozen features [N,256]/[N,4,256]; images retain the common method API.

        History is oldest -> newest. Only new control steps/reset lanes change.
        The gate always describes current depth, not any historical contact.
        """
        if vision.shape != (self.num_envs, FEATURE_DIM) or tactile.shape != (self.num_envs, 4, FEATURE_DIM):
            raise ValueError("Visuotactile-RL feature dimensions differ from the three-frame contract")
        gate, ratios = contact_gate(**depth)
        if gate.shape != (self.num_envs, 1):
            raise ValueError("Tactile depth batch size differs from the environment")
        pending = self.pending.clone()
        advance = ~pending & (self.last_step != step)
        self.values[pending] = tactile[pending, :, None, :]
        self.vision_values[pending] = vision[pending, None, :]
        self.values[advance, :, :-1] = self.values[advance, :, 1:].clone()
        self.values[advance, :, -1] = tactile[advance]
        self.vision_values[advance, :-1] = self.vision_values[advance, 1:].clone()
        self.vision_values[advance, -1] = vision[advance]
        update = pending | advance
        self.gate[update] = gate[update]
        self.contact_ratios[update] = ratios[update]
        self.last_step[update] = step
        self.pending[pending] = False
        return {VISION_KEY: self.vision_values.reshape(self.num_envs, -1).clone(),
                **{key: self.values[:, i].reshape(self.num_envs, -1).clone()
                   for i, key in enumerate(TACTILE_KEYS)}, GATE_KEY: self.gate.clone()}
