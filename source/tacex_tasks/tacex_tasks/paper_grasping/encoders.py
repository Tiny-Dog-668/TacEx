"""Frozen RGB encoders with isolated initialization and exact artifact restoration."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .artifacts import state_hash
from .protocol import ASSET_VERSION as VERSION


class PairwiseMean(nn.Module):
    def forward(self, x):
        return x.reshape(x.shape[0], 256, 2).mean(-1)


class UnusedEncoders(nn.Module):
    """P keeps the artifact layout without constructing or loading image networks."""

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"version": VERSION, "unused": True, "state_dict": {},
                    "state_hash": state_hash({}), "reason": "P actor and critic do not read image features"}, path)

    def forward(self, *args, **kwargs):
        raise RuntimeError("P must not run image encoders")


class FrozenEncoders(nn.Module):
    def __init__(self, seed=42, artifact=""):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        payload = torch.load(artifact, map_location="cpu", weights_only=True) if artifact else None
        if payload and payload.get("unused"):
            raise ValueError("A P unused-encoder artifact cannot initialize a sensory task")
        # Only CPU initialization consumes randomness. Do not perturb simulator/policy RNGs.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            backbone = resnet18(weights=None if payload else ResNet18_Weights.IMAGENET1K_V1)
            self.vision = nn.Sequential(*list(backbone.children())[:-1], nn.Flatten(), PairwiseMean())
            self.tactile = nn.Sequential(
                nn.Conv2d(3, 32, 3, 2, 1), nn.ReLU(),
                nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
                nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(128, 256), nn.ReLU(),
            )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        if payload:
            if payload.get("version") != VERSION or state_hash(payload["state_dict"]) != payload.get("state_hash"):
                raise ValueError("Frozen encoder artifact is invalid")
            self.load_state_dict(payload["state_dict"], strict=True)
        self.requires_grad_(False)
        self.eval()

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"version": VERSION, "state_dict": self.state_dict(),
                    "state_hash": state_hash(self.state_dict()),
                    "vision_weights": "ResNet18.IMAGENET1K_V1",
                    "tactile_initialization": "frozen_random_cnn"}, path)

    @torch.no_grad()
    def forward(self, rgb, tactile, vision_profile):
        """rgb [N,3,224,224], tactile [N,4,3,96,128], float32 in [0,1]."""
        if vision_profile == "Downsample32":
            rgb = F.interpolate(F.interpolate(rgb, size=(32, 32), mode="bilinear", align_corners=False),
                                size=(224, 224), mode="bilinear", align_corners=False)
        elif vision_profile != "Full":
            raise ValueError(f"Unknown vision profile: {vision_profile}")
        self.eval()
        return self.vision((rgb - self.mean) / self.std), self.tactile(
            tactile.flatten(0, 1)).reshape(rgb.shape[0], 4, 256)


class SelectiveEncoders(nn.Module):
    """No-contact protocol: construct and run only the actor's active modalities."""

    def __init__(self, modality, seed=42, artifact="", *, spatial=False, pool_size=4):
        super().__init__()
        if modality not in ("VP", "TP", "VTP"):
            raise ValueError(modality)
        self.modality = modality
        self.vision = self.tactile = None
        payload = torch.load(artifact, map_location="cpu", weights_only=True) if artifact else None
        # A2 has A1 tensor shapes, so shape validation alone cannot prevent a mix-up.
        if payload and "spatial_tactile" in payload and not spatial:
            raise ValueError("A paired touch asset requires its matching tactile task")
        # Optional provenance for the separate offline-pretrained experiment.
        # It is not a tensor/model input and does not alter legacy state_dicts.
        self.visual_pretraining = payload.get("visual_pretraining") if payload else None
        if payload and (payload.get("version") != VERSION or payload.get("modality") != modality
                        or state_hash(payload["state_dict"]) != payload.get("state_hash")):
            raise ValueError("Selective encoder modality/schema/hash mismatch")
        if "V" in modality:
            from torchvision.models import ResNet18_Weights, resnet18
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                backbone = resnet18(weights=None if payload else ResNet18_Weights.IMAGENET1K_V1)
                self.vision = nn.Sequential(*list(backbone.children())[:-1], nn.Flatten(), PairwiseMean())
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        if "T" in modality:
            # Separate RNG stream gives TP and VTP exactly the same frozen CNN.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed + 1)
                self.tactile = nn.Sequential(
                    nn.Conv2d(3, 32, 3, 2, 1), nn.ReLU(),
                    nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
                    nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(),
                    nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(128, 256), nn.ReLU())
        if spatial:
            from .tactile_pretraining.model import spatial_cnn
            self.tactile = spatial_cnn(pool_size)
        if payload:
            self.load_state_dict(payload["state_dict"], strict=True)
        self.requires_grad_(False)
        self.eval()

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": VERSION, "modality": self.modality, "state_dict": self.state_dict(),
                   "state_hash": state_hash(self.state_dict())}
        if self.visual_pretraining is not None:
            payload["visual_pretraining"] = self.visual_pretraining
        if hasattr(self, "spatial_tactile"):
            payload["spatial_tactile"] = self.spatial_tactile
        torch.save(payload, path)

    @torch.no_grad()
    def forward_spatial(self, rgb, tactile, vision_profile):
        """VTP: [N,49,256] row-major visual tokens and [N,4,256] touch.

        Reuses exactly the saved modules/weights. The original global forward
        and artifact schema remain unchanged; no alias modules are registered.
        """
        if self.vision is None or self.tactile is None:
            raise ValueError("Spatial visuotactile output requires VTP encoders")
        self.eval()
        if vision_profile == "Downsample32":
            rgb = F.interpolate(F.interpolate(rgb, (32,32), mode="bilinear", align_corners=False),
                                (224,224), mode="bilinear", align_corners=False)
        elif vision_profile != "Full":
            raise ValueError(vision_profile)
        # Original sequence: ResNet through layer4, avgpool, Flatten, PairwiseMean.
        spatial = self.vision[:-3]((rgb-self.mean)/self.std)
        if spatial.shape[1:] != (512,7,7):
            raise ValueError("Frozen spatial encoder must output [N,512,7,7]")
        tokens = spatial.flatten(2).transpose(1,2).reshape(rgb.shape[0],49,256,2).mean(-1)
        touch = self.tactile(tactile.flatten(0,1)).reshape(tactile.shape[0],4,256)
        return tokens,touch

    @torch.no_grad()
    def forward(self, rgb, tactile, vision_profile):
        self.eval()
        vision = touch = None
        if self.vision is not None:
            if vision_profile == "Downsample32":
                rgb = F.interpolate(F.interpolate(rgb, (32, 32), mode="bilinear", align_corners=False),
                                    (224, 224), mode="bilinear", align_corners=False)
            elif vision_profile != "Full":
                raise ValueError(vision_profile)
            vision = self.vision((rgb - self.mean) / self.std)
        if self.tactile is not None:
            touch = self.tactile(tactile.flatten(0, 1)).reshape(tactile.shape[0], 4, 256)
        return vision, touch
