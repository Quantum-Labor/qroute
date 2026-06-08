"""Routers: VQC quantum router, classical MLP baseline, and angle encoding."""

from __future__ import annotations

from qroute.router.classical import ClassicalRouter
from qroute.router.encoding import AngleEncoder
from qroute.router.quantum import QuantumRouter

__all__ = ["AngleEncoder", "ClassicalRouter", "QuantumRouter"]
