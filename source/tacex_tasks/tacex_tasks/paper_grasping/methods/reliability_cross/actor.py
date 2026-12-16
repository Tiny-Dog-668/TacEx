"""Spatial extension of the shared reliability actor, with a distinct policy type."""

from ..reliability_gate.actor import ReliabilityGateActor


class ReliabilityCrossActor(ReliabilityGateActor):
    def uses_spatial_attention(self):
        return True
