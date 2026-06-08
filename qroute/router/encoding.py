"""Token embedding to qubit rotation angles.

A learned linear projection maps a ``token_dim``-vector to ``2 * n_qubits``
angles: the first ``n_qubits`` are RY angles, the next ``n_qubits`` are RZ angles
(applied per qubit in the VQC router). This is the only data-dependent part of the
quantum router; the variational weights are separate.
"""

from __future__ import annotations

import torch
from torch import nn


class AngleEncoder(nn.Module):
    """Linear ``token_dim -> 2 * n_qubits`` angle encoder."""

    def __init__(self, token_dim: int, n_qubits: int = 3) -> None:
        super().__init__()
        self.n_qubits = n_qubits
        self.proj = nn.Linear(token_dim, 2 * n_qubits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(batch, token_dim) -> (batch, 2 * n_qubits)``."""
        return self.proj(x)
