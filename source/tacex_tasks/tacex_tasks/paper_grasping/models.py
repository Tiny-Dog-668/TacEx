"""Actor input whitelists and common privileged critic; no simulator dependencies."""

import torch
from torch import nn
from skrl.models.torch import Model, GaussianMixin, DeterministicMixin
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.utils.spaces.torch import unflatten_tensorized_space

from .fusion import FrozenFusionPolicy
from .protocol import CRITIC_DIMS, OBS_DIMS, TACTILE_KEYS
from .methods import get_method


def observations(states, space):
    return states if isinstance(states, dict) else unflatten_tensorized_space(space, states)


def mlp(input_dim, layers):
    modules = []
    for output_dim in layers:
        modules.extend((nn.Linear(input_dim, output_dim), nn.ELU()))
        input_dim = output_dim
    return nn.Sequential(*modules)


class PaperActor(FrozenFusionPolicy):
    """VTP is the frozen historical structure; TP shares its tactile GRU topology."""

    def __init__(self, observation_space, action_space, device, modality="P", **kwargs):
        if modality not in ("P", "VP", "TP", "VTP"):
            raise ValueError(modality)
        self.modality = modality
        super().__init__(observation_space, action_space, device, **kwargs)
        if modality != "VTP":
            # Remove unavailable branches, rather than train unused parameters.
            for name in ("occlusion_head", "alpha_gate", "tactile_token_proj", "tactile_sensor_embed",
                         "tactile_cross_proj", "query_norm", "context_norm", "tactile_visual_attn",
                         "attn_ff_norm", "attn_ff"):
                delattr(self, name)
            if modality in ("P", "VP"):
                del self.tactile_grus, self.tactile_heads, self.tactile_base_proj
            if modality in ("P", "TP"):
                del self.vision_proj
            self.mlp = mlp(18 if modality == "P" else 274, (256, 128, 64))

    def compute(self, inputs, role=""):
        obs = observations(inputs["states"], self.observation_space)
        if self.modality == "VTP":
            # Labels affect loss only; the inference path never needs auxiliary supervision.
            allowed = {key: obs[key] for key in ("proprio_obs", "third_resnet", *TACTILE_KEYS,
                                                "tactile_contact_ratio")}
            allowed["aux_occlusion_gt"] = obs["aux_occlusion_gt"] if self.training else torch.zeros_like(
                obs["proprio_obs"][:, :1])
            return super().compute({"states": allowed}, role)
        proprio = obs["proprio_obs"]
        if self.modality == "P":
            features = proprio
        elif self.modality == "VP":
            features = torch.cat((self.vision_proj(obs["third_resnet"]), proprio), -1)
        else:
            latents = []
            for key in TACTILE_KEYS:
                # [N,2560] -> [N,10,256] -> final hidden [N,64] -> [N,128].
                _, hidden = self.tactile_grus[key](obs[key].reshape(-1, 10, 256))
                latents.append(self.tactile_heads[key](hidden[-1]))
            features = torch.cat((self.tactile_base_proj(torch.cat(latents, -1)), proprio), -1)
        return self.mu(self.mlp(features)), self.log_std_parameter, {}


class PaperCritic(DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device, **kwargs):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self, clip_actions=False)
        self.net = nn.Sequential(mlp(sum(CRITIC_DIMS.values()), (512, 256, 128, 64)), nn.Linear(64, 1))

    def compute(self, inputs, role=""):
        obs = observations(inputs["states"], self.observation_space)
        return self.net(torch.cat([obs[key] for key in CRITIC_DIMS], -1)), {}


class StateBaselineActor(GaussianMixin, Model):
    """Compact P/VP actor for the no-contact protocol; no dummy tactile inputs."""

    def __init__(self, observation_space, action_space, device, modality="P", **kwargs):
        if modality not in ("P", "VP"):
            raise ValueError(modality)
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(self, clip_actions=False, clip_log_std=True,
                               min_log_std=-20., max_log_std=2., reduction="sum")
        self.modality = modality
        if modality == "VP":
            self.vision_proj = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 256), nn.ELU())
        self.mlp = mlp(18 if modality == "P" else 274, (256, 128, 64))
        self.mu = nn.Linear(64, self.num_actions)
        self.log_std_parameter = nn.Parameter(torch.zeros(self.num_actions))

    def compute(self, inputs, role=""):
        obs = observations(inputs["states"], self.observation_space)
        features = obs["proprio_obs"]
        if self.modality == "VP":
            features = torch.cat((self.vision_proj(obs["third_resnet"]), features), -1)
        return self.mu(self.mlp(features)), self.log_std_parameter, {}


class PaperStateScaler(RunningStandardScaler):
    """Normalize features independently; preserve label/contact probability units."""

    def __init__(self, size, device=None, **kwargs):
        super().__init__(size=size, device=device, **kwargs)
        self.probability_slices = []
        offset = 0
        # skrl flatten/unflatten sorts Dict keys lexicographically.
        spaces = getattr(size, "spaces", None)
        if spaces is None:
            raise ValueError("Paper scaler requires a dictionary observation space")
        for key in sorted(spaces):
            dim = spaces[key].shape[0]
            if key in ("aux_occlusion_gt", "tactile_contact_ratio", "tactile_dynamic_stats", "tactile_gate",
                       "aux_contact_gt", "aux_pair_time"):
                self.probability_slices.append(slice(offset, offset + dim))
            offset += dim
        if self.running_mean.numel() != offset:
            raise ValueError("Paper observation shape mismatch")

    def forward(self, x, train=False, inverse=False, **kwargs):
        result = super().forward(x, train=train, inverse=inverse, **kwargs)
        for span in self.probability_slices:
            result[..., span] = x[..., span]
        return result


def make_actor(observation_space, action_space, device, policy_configuration):
    """Single factory used by training, evaluation and simulator smoke checks."""
    kwargs = dict(policy_configuration)
    configured_class = kwargs.pop("class")
    variant = kwargs.pop("policy_variant", "default")
    method = get_method(variant)
    if method is not None:
        if configured_class != method.ACTOR_CLASS_NAME:
            raise ValueError("Configured actor class does not match the paper method")
        actor_type = method.actor_class()
    else:
        if configured_class not in ("PaperActor", "StateBaselineActor"):
            raise ValueError(f"Unknown baseline actor class: {configured_class}")
        actor_type = (StateBaselineActor if kwargs["modality"] in ("P", "VP")
                      and TACTILE_KEYS[0] not in observation_space.spaces else PaperActor)
    return actor_type(observation_space, action_space, device, **kwargs)
