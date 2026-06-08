"""Variational quantum circuit (VQC) Mixture-of-Experts router.

``n_qubits`` qubits give ``2 ** n_qubits`` computational basis states; measuring
the probability of each state yields one routing score per expert. For the toy
(``n_qubits = 3``) that is exactly 8 experts. The circuit is: a data encoding
layer (RY/RZ from the learned angles), then ``p`` variational layers of RY/RZ
rotations plus a CNOT ring, then ``qml.probs`` over all qubits.

The variational parameter count is ``p * n_qubits * 2`` (12 for the toy), trained
end to end with PyTorch via ``diff_method="backprop"`` on ``default.qubit``.
"""

from __future__ import annotations

from typing import Any

import pennylane as qml
import torch
from torch import nn

from qroute.router.encoding import AngleEncoder


def _make_circuit(n_qubits: int, p: int) -> Any:
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(angles: Any, weights: Any) -> Any:
        # Data encoding (angles: (..., 2 * n_qubits)).
        for i in range(n_qubits):
            qml.RY(angles[..., i], wires=i)
        for i in range(n_qubits):
            qml.RZ(angles[..., n_qubits + i], wires=i)
        # Variational layers (weights: (p, n_qubits, 2)).
        for layer in range(p):
            for i in range(n_qubits):
                qml.RY(weights[layer, i, 0], wires=i)
            for i in range(n_qubits):
                qml.RZ(weights[layer, i, 1], wires=i)
            if n_qubits >= 2:
                for i in range(n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % n_qubits])
        return qml.probs(wires=list(range(n_qubits)))

    return circuit


class QuantumRouter(nn.Module):
    """VQC router: token -> ``2 ** n_qubits`` expert routing probabilities."""

    def __init__(self, token_dim: int, n_qubits: int = 3, p: int = 2, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.n_qubits = n_qubits
        self.p = p
        self.n_experts = 2**n_qubits
        self.encoder = AngleEncoder(token_dim, n_qubits)
        self.weights = nn.Parameter(0.1 * torch.randn(p, n_qubits, 2))
        self._circuit = _make_circuit(n_qubits, p)
        # PennyLane default.qubit computes in float64; keep the module in double
        # so torch autograd dtypes match the circuit output.
        self.double()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(batch, token_dim) -> (batch, n_experts)`` routing probabilities."""
        angles = self.encoder(x.to(self.weights.dtype))
        probs: torch.Tensor = self._circuit(angles, self.weights)
        return probs

    def n_vqc_params(self) -> int:
        """Number of variational (non-encoding) parameters."""
        return int(self.weights.numel())

    def n_total_params(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())
