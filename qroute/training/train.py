"""Training loop for the toy MoE with a selectable router."""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from qroute.router.classical import ClassicalRouter
from qroute.router.quantum import QuantumRouter
from qroute.training.toy_moe import ToyMoE, make_synthetic_clusters
from qroute.utils.config import ToyConfig, TrainConfig

RouterKind = Literal["quantum", "classical"]


def build_router(kind: RouterKind, token_dim: int, n_experts: int, seed: int) -> nn.Module:
    if kind == "quantum":
        return QuantumRouter(token_dim, n_qubits=n_experts.bit_length() - 1, seed=seed)
    if kind == "classical":
        return ClassicalRouter(token_dim, n_experts=n_experts, seed=seed)
    raise ValueError(f"unknown router kind {kind!r}; use 'quantum' or 'classical'")


def _accuracy(model: ToyMoE, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        logits = model(x, training=False)
        acc = float((logits.argmax(dim=-1) == y).float().mean())
    model.train()
    return acc


def train_toy_moe(
    kind: RouterKind,
    toy: ToyConfig | None = None,
    train_cfg: TrainConfig | None = None,
) -> dict[str, float | str | int]:
    """Train the toy MoE with the given router; return a metrics dict."""
    toy = toy or ToyConfig()
    train_cfg = train_cfg or TrainConfig()
    torch.manual_seed(train_cfg.seed)

    x, y = make_synthetic_clusters(
        toy.token_dim, toy.n_clusters, toy.n_per_cluster, toy.noise, toy.seed
    )
    n_val = int(len(x) * train_cfg.val_fraction)
    x_val, y_val = x[:n_val], y[:n_val]
    x_tr, y_tr = x[n_val:], y[n_val:]

    router = build_router(kind, toy.token_dim, toy.n_experts, train_cfg.seed)
    model = ToyMoE(router, toy.token_dim, toy.n_experts, toy.n_classes, toy.top_k).double()
    opt = torch.optim.Adam(model.parameters(), lr=train_cfg.lr)
    loss_fn = nn.CrossEntropyLoss()

    final_loss = 0.0
    for _ in range(train_cfg.epochs):
        perm = torch.randperm(len(x_tr))
        for start in range(0, len(x_tr), train_cfg.batch_size):
            idx = perm[start : start + train_cfg.batch_size]
            opt.zero_grad()
            logits = model(x_tr[idx], tau=train_cfg.tau, training=True)
            loss = loss_fn(logits, y_tr[idx])
            loss.backward()
            opt.step()
            final_loss = float(loss.detach())

    return {
        "router": kind,
        "final_loss": round(final_loss, 4),
        "train_acc": round(_accuracy(model, x_tr, y_tr), 4),
        "val_acc": round(_accuracy(model, x_val, y_val), 4),
        "router_params": sum(int(p.numel()) for p in router.parameters()),
        "epochs": train_cfg.epochs,
        "n_experts": toy.n_experts,
        "top_k": toy.top_k,
    }
