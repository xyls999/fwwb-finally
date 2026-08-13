"""Robust locomotion recovery components.

Training-only perturbations live in this package.  Deployment code imports the
same deterministic action transform so policy training and ONNX inference use
identical semantics.
"""

from agent_ppo.recovery.contracts import RecoveryContract

__all__ = ["RecoveryContract"]

