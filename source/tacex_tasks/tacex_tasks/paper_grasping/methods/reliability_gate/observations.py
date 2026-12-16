"""Ten-frame tactile histories, current visual features and depth contact areas."""

import torch

from ...state import TactileHistory
from ...protocol import SENSORS, TACTILE_KEYS
from ..visuotactile_rl.observations import contact_gate
from .config import WINDOW, FEATURE_DIM, VISION_TOKENS, VISION_KEY, SPATIAL_KEY, CONTACT_KEY


def depth_measurements(env):
    maps, surfaces, thicknesses = [], [], []
    for name in SENSORS:
        sensor = getattr(env, f"gsmini_{name}")
        depth = sensor.data.output.get("height_map")
        width, height = sensor.cfg.sensor_camera_cfg.resolution
        if depth is None or depth.shape != (env.num_envs, height, width):
            raise ValueError(f"Reliability gating requires tactile height_map in millimetres: {name}")
        maps.append(depth)
        optical = sensor.cfg.optical_sim_cfg
        thicknesses.append(float(optical.gelpad_height) * 1000.)
        surfaces.append((float(optical.gelpad_to_camera_min_distance) + float(optical.gelpad_height)) * 1000.)
    return dict(depth_mm=torch.stack(maps, dim=1), surface_mm=surfaces, gel_mm=thicknesses,
                indentation_threshold_mm=env.cfg.reliability_indentation_threshold_mm,
                area_threshold=env.cfg.reliability_contact_area_threshold)


class ReliabilityObservations(TactileHistory):
    def __init__(self, num_envs, device, spatial=False):
        super().__init__(num_envs, device, window=WINDOW)
        self.num_envs, self.spatial = num_envs, spatial
        shape = (num_envs, VISION_TOKENS, FEATURE_DIM) if spatial else (num_envs, FEATURE_DIM)
        self.vision = torch.zeros(shape, device=device)
        self.ratios = torch.zeros((num_envs, 4), device=device)

    def reset(self, env_ids):
        super().reset(env_ids)
        self.vision[env_ids] = 0
        self.ratios[env_ids] = 0

    @torch.no_grad()
    def update(self, vision, tactile, images, step, **depth):
        if vision.shape != self.vision.shape or tactile.shape != (self.num_envs, 4, FEATURE_DIM):
            raise ValueError("Reliability visual/tactile features violate the observation contract")
        if not torch.isfinite(vision).all() or not torch.isfinite(tactile).all():
            raise ValueError("Nonfinite reliability encoder features")
        _, ratios = contact_gate(**depth)  # Validates units/configuration and rejects missing/nonfinite depth.
        if ratios.shape != (self.num_envs, 4):
            raise ValueError("Depth contact batch differs from the environment")
        update = self.pending | (self.last_step != step)
        self.vision[update] = vision[update]
        self.ratios[update] = ratios[update]
        super().update(tactile, step)
        result = {VISION_KEY: (self.vision.mean(1) if self.spatial else self.vision).clone(),
                  **{key: self.values[:, i].reshape(self.num_envs, -1).clone()
                     for i, key in enumerate(TACTILE_KEYS)}, CONTACT_KEY: self.ratios.clone()}
        if self.spatial:
            result[SPATIAL_KEY] = self.vision.reshape(self.num_envs, -1).clone()
        return result
