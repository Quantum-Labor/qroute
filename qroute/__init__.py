"""QRoute - quantum (VQC) Mixture-of-Experts router for LLMs.

Project 3 of 3 in the Quantum Co-Processor research program (after QVerify and
QAgent). Phase 1 is a working prototype on a toy MoE; the full-scale 128-expert
plan is in docs/design.md.
"""

from __future__ import annotations

__version__ = "0.1.0"

from qroute.utils.config import ToyConfig, TrainConfig

__all__ = ["ToyConfig", "TrainConfig", "__version__"]
