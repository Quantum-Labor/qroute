"""Configuration defaults for QRoute.

Phase 1 is locked to a toy MoE: 8 experts, top-2 routing, 3 qubits (2^3 = 8
computational basis states, one per expert). The full-scale target (7 qubits,
128 experts, top-8) lives in docs/design.md.
"""

from __future__ import annotations

from dataclasses import dataclass

# Toy MoE (locked Phase-1 scope).
N_QUBITS = 3
N_EXPERTS = 8  # = 2 ** N_QUBITS
TOP_K = 2


@dataclass(frozen=True)
class ToyConfig:
    """Synthetic clustered classification task for the toy MoE."""

    token_dim: int = 16
    n_experts: int = 8
    n_classes: int = 8
    top_k: int = 2
    n_clusters: int = 8
    n_per_cluster: int = 128
    noise: float = 0.6
    seed: int = 0


@dataclass(frozen=True)
class TrainConfig:
    """Training hyper-parameters for the toy MoE."""

    epochs: int = 40
    lr: float = 0.05
    batch_size: int = 64
    tau: float = 1.0  # Gumbel-softmax temperature
    val_fraction: float = 0.25
    seed: int = 0
