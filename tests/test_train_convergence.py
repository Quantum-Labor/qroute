"""Toy MoE training: a fast smoke test and slow convergence checks."""

from __future__ import annotations

import pytest

from qroute.training.train import build_router, train_toy_moe
from qroute.utils.config import ToyConfig, TrainConfig


def test_train_smoke_runs() -> None:
    """Fast: the training loop runs end to end and returns metrics."""
    metrics = train_toy_moe(
        "classical",
        ToyConfig(n_per_cluster=8, seed=0),
        TrainConfig(epochs=1, seed=0),
    )
    assert metrics["router"] == "classical"
    assert 0.0 <= metrics["val_acc"] <= 1.0
    assert metrics["router_params"] > 0


def test_build_router_unknown_raises() -> None:
    with pytest.raises(ValueError):
        build_router("bogus", 16, 8, 0)  # type: ignore[arg-type]


@pytest.mark.slow
def test_quantum_router_converges() -> None:
    metrics = train_toy_moe(
        "quantum",
        ToyConfig(n_per_cluster=64, seed=0),
        TrainConfig(epochs=25, seed=0),
    )
    assert metrics["val_acc"] >= 0.8


@pytest.mark.slow
def test_classical_router_converges() -> None:
    metrics = train_toy_moe(
        "classical",
        ToyConfig(n_per_cluster=64, seed=0),
        TrainConfig(epochs=25, seed=0),
    )
    assert metrics["val_acc"] >= 0.8
