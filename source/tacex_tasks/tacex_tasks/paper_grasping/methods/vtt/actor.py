"""Official-scale VTT fusion, adapted to frozen image features and PPO."""

import torch
from torch import nn
from skrl.models.torch import Model, GaussianMixin

from ...models import observations,mlp
from ...protocol import TACTILE_KEYS
from .config import VISION_KEY,VISION_TOKENS,FEATURE_DIM
from .transformer import VTTBackbone
from .auxiliary import auxiliary_loss


class VTTActor(GaussianMixin,Model):
    requires_auxiliary_raw_states = True
    backbone_type = VTTBackbone

    def __init__(self,observation_space,action_space,device,modality="VTP",embed_dim=384,
                 depth=6,num_heads=8,mlp_ratio=4,dropout=0.,mlp_layers=(256,128,64),
                 contact_loss_weight=1.,alignment_loss_weight=1.):
        if (modality != "VTP" or embed_dim != self.backbone_type.embed_dim
                or (depth,num_heads,mlp_ratio,dropout) != (6,8,4,0.)
                or tuple(mlp_layers) != (256,128,64) or contact_loss_weight != 1. or alignment_loss_weight != 1.):
            raise ValueError("VTT architecture/loss weights differ from the registered method")
        Model.__init__(self,observation_space,action_space,device)
        GaussianMixin.__init__(self,clip_actions=False,clip_log_std=True,min_log_std=-20.,max_log_std=2.,reduction="sum")
        expected = {VISION_KEY:VISION_TOKENS*FEATURE_DIM,**{key:FEATURE_DIM for key in TACTILE_KEYS},"proprio_obs":18}
        for key,dim in expected.items():
            if key not in observation_space.spaces or observation_space.spaces[key].shape != (dim,):
                raise ValueError(f"VTT observation mismatch: {key}")
        if self.num_actions != 5:
            raise ValueError("VTT paper tasks retain five actions")
        self.modality = modality
        self.contact_loss_weight,self.alignment_loss_weight = contact_loss_weight,alignment_loss_weight
        self.backbone = self.backbone_type()
        self.compress_tokens = nn.Sequential(nn.Linear(embed_dim,96),nn.LeakyReLU(.2),nn.Linear(96,32))
        self.compress = nn.Sequential(nn.Linear(55*32,640),nn.LeakyReLU(.2),nn.Linear(640,288))
        self.mlp = mlp(288+18,mlp_layers)
        self.mu = nn.Linear(64,5)
        self.log_std_parameter = nn.Parameter(torch.zeros(5))
        self.alignment_head = nn.Linear(embed_dim,1)
        self.contact_head = nn.Linear(embed_dim,1)

    def perception(self,obs):
        return (obs[VISION_KEY].reshape(-1,VISION_TOKENS,FEATURE_DIM),
                torch.stack([obs[key] for key in TACTILE_KEYS],dim=1))

    def _fuse(self, vision, touch, return_attention, learning):
        tokens,weights = self.backbone(vision,touch,return_attention)
        return tokens, {"vtt_attention_weights": weights} if weights is not None else {}

    def compute(self,inputs,role=""):
        obs = observations(inputs["states"],self.observation_space)
        vision,touch = self.perception(obs)
        learning = self.training and torch.is_grad_enabled()
        tokens,extra = self._fuse(vision,touch,inputs.get("return_attention",False),learning)
        latent = self.compress(self.compress_tokens(tokens).flatten(1))
        mean = self.mu(self.mlp(torch.cat((latent,obs["proprio_obs"]),dim=-1)))
        # Action collection/evaluation does not need or read auxiliary labels.
        if learning:
            raw_obs = observations(inputs.get("aux_raw_states",inputs["states"]),self.observation_space)
            extra["aux_loss"],extra["aux_metrics"] = auxiliary_loss(self,obs,raw_obs,tokens)
        return mean,self.log_std_parameter,extra
