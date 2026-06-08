"""Toy Mixture-of-Experts model and a synthetic clustered dataset.

The dataset is ``n_clusters`` Gaussian blobs in ``token_dim`` space; the label is
the cluster id. A working router learns to send each token to experts that
specialise on its cluster. Experts are small linear classifiers; the MoE output
is the routing-weighted sum of expert logits. Router and experts train jointly.
"""

from __future__ import annotations

import torch
from torch import nn

from qroute.training.gumbel import differentiable_topk


def make_synthetic_clusters(
    token_dim: int,
    n_clusters: int,
    n_per_cluster: int,
    noise: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(X, Y)``: clustered points and their cluster-id labels (shuffled)."""
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(n_clusters, token_dim, generator=g) * 3.0
    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    for c in range(n_clusters):
        pts = centers[c] + noise * torch.randn(n_per_cluster, token_dim, generator=g)
        xs.append(pts)
        ys.append(torch.full((n_per_cluster,), c, dtype=torch.long))
    x = torch.cat(xs).double()  # float64 to match the quantum router pipeline
    y = torch.cat(ys)
    perm = torch.randperm(x.shape[0], generator=g)
    return x[perm], y[perm]


class Expert(nn.Module):
    """A single expert: a linear map from token to class logits."""

    def __init__(self, token_dim: int, n_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(token_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class ToyMoE(nn.Module):
    """Router + ``n_experts`` experts with differentiable top-k combination."""

    def __init__(
        self,
        router: nn.Module,
        token_dim: int,
        n_experts: int,
        n_classes: int,
        top_k: int,
    ) -> None:
        super().__init__()
        self.router = router
        self.top_k = top_k
        self.n_experts = n_experts
        self.experts = nn.ModuleList([Expert(token_dim, n_classes) for _ in range(n_experts)])

    def forward(self, x: torch.Tensor, tau: float = 1.0, training: bool = True) -> torch.Tensor:
        """``(batch, token_dim) -> (batch, n_classes)`` class logits."""
        scores = self.router(x)
        weights = differentiable_topk(
            scores, self.top_k, tau=tau, hard=not training, training=training
        )
        expert_out = torch.stack([e(x) for e in self.experts], dim=1)  # (batch, n_experts, classes)
        return torch.einsum("be,bec->bc", weights, expert_out)
