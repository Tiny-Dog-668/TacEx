"""XY pseudo-label predictor: training supervision, never an actor input."""

from pathlib import Path

import torch
from torch import nn

from .artifacts import file_hash, state_hash, verify_code
from .protocol import ASSET_VERSION as VERSION


class XYOcclusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(),
                                 nn.Linear(64, 1), nn.Sigmoid())
        self.register_buffer("mean", torch.zeros(2))
        self.register_buffer("std", torch.ones(2))

    def forward(self, xy):
        return self.net((xy - self.mean) / self.std)

    @classmethod
    def load(cls, path, scene_hash, object_name, device):
        if not path or not Path(path).is_file():
            raise FileNotFoundError("VTP requires --occlusion_predictor from the new paper label pipeline")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (payload.get("version") != VERSION or payload.get("scene_hash") != scene_hash
                or payload.get("object_name") != object_name
                or state_hash(payload["state_dict"]) != payload.get("state_hash")):
            raise ValueError("Occlusion predictor object/scene/weight contract mismatch")
        if "code" not in payload:
            raise ValueError("Occlusion predictor has no source provenance")
        verify_code(payload["code"])
        model = cls()
        model.load_state_dict(payload["state_dict"], strict=True)
        model.requires_grad_(False)
        model.eval()
        return model.to(device)


def predictor_file_hash(path):
    return file_hash(path) if path else None
