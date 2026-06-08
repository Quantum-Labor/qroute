"""Tests for the token-to-angle encoder."""

from __future__ import annotations

import torch

from qroute.router.encoding import AngleEncoder


def test_encoder_output_shape() -> None:
    enc = AngleEncoder(16, n_qubits=3)
    angles = enc(torch.randn(5, 16))
    assert angles.shape == (5, 6)  # 2 * n_qubits


def test_encoder_is_deterministic() -> None:
    torch.manual_seed(0)
    enc = AngleEncoder(16, n_qubits=3)
    x = torch.randn(3, 16)
    assert torch.allclose(enc(x), enc(x))
