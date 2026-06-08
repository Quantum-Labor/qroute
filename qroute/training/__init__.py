"""Training: differentiable top-k, toy MoE, and the training loop."""

from __future__ import annotations

from qroute.training.gumbel import differentiable_topk, gumbel_noise
from qroute.training.toy_moe import Expert, ToyMoE, make_synthetic_clusters
from qroute.training.train import build_router, train_toy_moe

__all__ = [
    "Expert",
    "ToyMoE",
    "build_router",
    "differentiable_topk",
    "gumbel_noise",
    "make_synthetic_clusters",
    "train_toy_moe",
]
