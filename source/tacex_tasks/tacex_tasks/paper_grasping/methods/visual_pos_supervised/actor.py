"""Original VTP fusions; visual gradients come only from an explicit XY loss."""

import torch
from torch.nn import functional as F

from ...models import PaperActor, observations
from ..vtp_weighted_concat.actor import VTPWeightedConcatActor
from ..visual_pos_aux.actor import VisualPositionMixin


class SupervisedVisualMixin(VisualPositionMixin):
    def compute(self, inputs, role=''):
        obs = observations(inputs['states'], self.observation_space)
        features = inputs.get('visual_features')
        if features is None:
            # Collection/evaluation: exactly one frozen forward for the action.
            # The agent records these same features, never a later re-encoding.
            with torch.no_grad():
                features = self.encode_vision(obs['third_rgb32'])
        if features.shape != (obs['third_rgb32'].shape[0], 256):
            raise ValueError('Cached visual features must have shape [B,256]')
        features = features.detach()
        allowed = {k: obs[k] for k in (*self.tactile_keys, self.proprio_key,
                                      self.aux_tactile_contact_gt_key)}
        allowed[self.vision_key] = features
        allowed[self.aux_occlusion_gt_key] = (obs[self.aux_occlusion_gt_key] if self.training
                                              else torch.zeros_like(features[:, :1]))
        # Dispatch straight to the unchanged fusion, bypassing the end-to-end
        # VisualPositionMixin.compute and its position loss during PPO.
        mu, log_std, outputs = self.fusion_actor_class.compute(self, {'states': allowed}, role)
        outputs['visual_features'] = features
        return mu, log_std, outputs

    def supervised_parameters(self):
        return list(self.vision_encoder.parameters()) + list(self.position_head.parameters())

    def position_objective(self, states):
        """[B,13367] raw rollout states -> scalar XY MSE and detached metrics.

        Labels are current object XY in environment-local world axes (meters),
        normalized with the same training bounds as the end-to-end experiment.
        Fusion/action/critic modules are never called on this path.
        """
        obs = observations(states, self.observation_space)
        features = self.encode_vision(obs['third_rgb32'])
        prediction = self.position_head(features)
        target_xy = obs['aux_object_xy'].detach()
        target = (target_xy - self.position_center) / self.position_scale
        loss = F.mse_loss(prediction, target)
        error_mm = ((prediction.detach() * self.position_scale + self.position_center)
                    - target_xy).abs() * 1000
        return self.position_aux_weight * loss, {
            'visual_position_loss': loss.detach(),
            'visual_position_x_mae_mm': error_mm[:, 0].mean(),
            'visual_position_y_mae_mm': error_mm[:, 1].mean(),
            'visual_position_l2_mm': torch.linalg.vector_norm(error_mm, dim=-1).mean(),
        }


class VTPVisualPosSupActor(SupervisedVisualMixin, PaperActor):
    fusion_actor_class = PaperActor


class VTPWeightedConcatVisualPosSupActor(SupervisedVisualMixin, VTPWeightedConcatActor):
    fusion_actor_class = VTPWeightedConcatActor
