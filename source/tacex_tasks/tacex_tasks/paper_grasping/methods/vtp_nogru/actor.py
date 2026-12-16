"""Per-sensor current-frame projection instead of the original two-layer GRU."""

import torch
from torch import nn

from ...models import PaperActor


class VTPNoGRUActor(PaperActor):
    def __init__(self, observation_space, action_space, device, modality="VTP",
                 tactile_time_window=1, **kwargs):
        if modality != "VTP" or tactile_time_window != 1:
            raise ValueError("VTP-NoGRU requires current-frame VTP observations")
        # Initialize common layers in the same order as original VTP, then
        # remove recurrent modules so no GRU weights survive in the checkpoint.
        super().__init__(observation_space, action_space, device, modality=modality,
                         tactile_time_window=1, **kwargs)
        if any(self._obs_dims[key] != 256 for key in self.tactile_keys):
            raise ValueError("VTP-NoGRU requires one 256-D tactile feature per sensor")
        del self.tactile_grus
        self.tactile_current_proj = nn.ModuleDict({key: nn.Sequential(
            nn.Linear(256, 64), nn.ELU()) for key in self.tactile_keys})

    def _encode_tactile_tokens(self, obs, batch_size):
        latents, tokens = [], []
        for key in self.tactile_keys:
            # [B,256] -> [B,64], replacing the GRU's final hidden state.
            hidden = self.tactile_current_proj[key](self._flatten_obs(obs, key, batch_size))
            latent = self.tactile_heads[key](hidden)  # original LN64/Linear64->128/ELU
            latents.append(latent)
            tokens.append(self.tactile_token_proj[key](latent))
        return torch.cat(latents, dim=-1), torch.stack(tokens, dim=1)
