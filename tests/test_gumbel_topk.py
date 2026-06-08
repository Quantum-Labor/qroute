"""Tests for the differentiable top-k (Gumbel-softmax)."""

from __future__ import annotations

import pytest
import torch

from qroute.training.gumbel import differentiable_topk, gumbel_noise


def _scores(rows: int = 4, n: int = 8) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.softmax(torch.randn(rows, n, dtype=torch.float64), dim=-1)


def test_inference_is_hard_topk() -> None:
    w = differentiable_topk(_scores(), 2, training=False)
    assert ((w > 0).sum(-1) == 2).all()
    assert torch.allclose(w.sum(-1), torch.ones(4, dtype=w.dtype), atol=1e-5)


def test_training_is_soft_and_differentiable() -> None:
    logits = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
    w = differentiable_topk(torch.softmax(logits, -1), 2, training=True)
    assert torch.allclose(w.sum(-1), torch.ones(4, dtype=w.dtype), atol=1e-5)
    w.sum().backward()
    assert logits.grad is not None


def test_invalid_k_raises() -> None:
    with pytest.raises(ValueError):
        differentiable_topk(_scores(), 9, training=False)


def test_gumbel_noise_shape() -> None:
    noise = gumbel_noise(torch.Size([3, 8]), torch.device("cpu"))
    assert noise.shape == (3, 8)
