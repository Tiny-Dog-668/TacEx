"""Training-only contact classification and balanced temporal-mismatch loss."""

import torch
from torch.nn import functional as F

from ...protocol import TACTILE_KEYS
from .config import CONTACT_KEY, TIME_KEY, PAIR_TOLERANCE, TIME_MODULUS


@torch.no_grad()
def negative_pairs(raw_obs, permutation=None):
    """Donors may cross lanes/episodes, but must differ in time and raw touch.

    No pairwise B*B*feature tensor is built. Invalid random donors are skipped;
    no resampling loop can hang on a static/no-contact batch.
    """
    touch = torch.stack([raw_obs[key] for key in TACTILE_KEYS],dim=1)
    batch = touch.shape[0]
    time = raw_obs[TIME_KEY].reshape(batch)
    if not torch.isfinite(time).all() or ((time < 0) | (time >= TIME_MODULUS) | (time != time.floor())).any():
        raise ValueError("Invalid VTT auxiliary control-time identifier")
    indices = torch.randperm(batch,device=touch.device) if permutation is None else permutation
    if (indices.shape != (batch,) or indices.dtype != torch.long
            or not torch.equal(indices.sort().values,torch.arange(batch,device=touch.device))):
        raise ValueError("VTT negative donors must form a batch permutation")
    valid = ((indices != torch.arange(batch,device=touch.device)) & (time[indices] != time)
             & ((touch[indices]-touch).abs().amax(dim=(1,2)) > PAIR_TOLERANCE))
    return indices,valid


def auxiliary_loss(actor, obs, raw_obs, tokens):
    targets = raw_obs[CONTACT_KEY]
    if (targets.shape != (tokens.shape[0],1) or not torch.isfinite(targets).all()
            or not ((targets == 0) | (targets == 1)).all()):
        raise ValueError("VTT requires raw measured binary contact supervision during updates")
    contact_logits = actor.contact_head(tokens[:,1])
    contact_loss = F.binary_cross_entropy_with_logits(contact_logits,targets)
    donors,valid = negative_pairs(raw_obs)
    zero = tokens.new_zeros(())
    alignment_loss,alignment_accuracy = zero,zero
    if valid.any():
        # Labels/time metadata do not enter the backbone; neither do proprio or
        # privileged states. The negative branch never calls compression/mu/value.
        vision,touch = actor.perception(obs)
        negative_tokens,_ = actor.backbone(vision[valid],touch[donors[valid]])
        positive_logits = actor.alignment_head(tokens[valid,0])
        negative_logits = actor.alignment_head(negative_tokens[:,0])
        alignment_loss = .5 * (F.binary_cross_entropy_with_logits(positive_logits,torch.ones_like(positive_logits))
                              + F.binary_cross_entropy_with_logits(negative_logits,torch.zeros_like(negative_logits)))
        alignment_accuracy = .5 * ((positive_logits >= 0).float().mean() + (negative_logits < 0).float().mean())
    metrics = {"contact_loss":contact_loss.detach(),"alignment_loss":alignment_loss.detach(),
               "contact_accuracy":((contact_logits >= 0) == targets.bool()).float().mean().detach(),
               "alignment_accuracy":alignment_accuracy.detach(),"alignment_valid_fraction":valid.float().mean()}
    return actor.contact_loss_weight*contact_loss + actor.alignment_loss_weight*alignment_loss,metrics
