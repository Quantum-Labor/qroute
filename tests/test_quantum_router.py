"""Tests for the VQC quantum router."""

from __future__ import annotations

import torch

from qroute.router.quantum import QuantumRouter


def test_router_output_is_a_distribution() -> None:
    qr = QuantumRouter(16, n_qubits=3, p=2, seed=0)
    probs = qr(torch.randn(4, 16))
    assert probs.shape == (4, 8)  # 2 ** n_qubits experts
    assert torch.allclose(probs.sum(-1), torch.ones(4, dtype=probs.dtype), atol=1e-5)
    assert (probs >= 0).all()


def test_vqc_param_count() -> None:
    qr = QuantumRouter(16, n_qubits=3, p=2)
    assert qr.n_vqc_params() == 12  # p * n_qubits * 2


def test_gradient_flows_to_weights_and_encoder() -> None:
    qr = QuantumRouter(16, seed=0)
    qr(torch.randn(3, 16)).sum().backward()
    assert qr.weights.grad is not None
    assert qr.encoder.proj.weight.grad is not None
