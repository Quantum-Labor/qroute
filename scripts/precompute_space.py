"""Train both routers and bake toy-MoE results into JSON for the HF Space.

Captures, for the VQC and classical routers: per-epoch training loss, final
train/val accuracy and parameter count, expert utilization (+ Gini load-balance)
over the validation set, and the routing probabilities for one example token per
cluster. Faithful to the README config (ToyConfig / TrainConfig defaults), so the
Space serves the same numbers the README documents.

Run:  python scripts/precompute_space.py   (fast: ~30s on CPU)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from qroute.router.classical import ClassicalRouter
from qroute.router.quantum import QuantumRouter
from qroute.training.toy_moe import ToyMoE, make_synthetic_clusters
from qroute.utils.config import ToyConfig, TrainConfig

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "space" / "precomputed" / "toy_results.json"


def _gini(counts: list[int]) -> float:
    xs = sorted(float(c) for c in counts)
    n = len(xs)
    total = sum(xs)
    if total == 0:
        return 0.0
    cum = sum((i + 1) * x for i, x in enumerate(xs))
    return (2.0 * cum) / (n * total) - (n + 1) / n


def _build_router(kind: str, token_dim: int, n_experts: int, seed: int) -> nn.Module:
    if kind == "quantum":
        return QuantumRouter(token_dim, n_qubits=n_experts.bit_length() - 1, seed=seed)
    return ClassicalRouter(token_dim, n_experts=n_experts, seed=seed)


def train_capture(
    kind: str,
    toy: ToyConfig,
    tcfg: TrainConfig,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
) -> tuple[nn.Module, dict[str, Any]]:
    torch.manual_seed(tcfg.seed)
    router = _build_router(kind, toy.token_dim, toy.n_experts, tcfg.seed)
    model = ToyMoE(router, toy.token_dim, toy.n_experts, toy.n_classes, toy.top_k).double()
    opt = torch.optim.Adam(model.parameters(), lr=tcfg.lr)
    loss_fn = nn.CrossEntropyLoss()

    losses: list[float] = []
    for _ in range(tcfg.epochs):
        perm = torch.randperm(len(x_tr))
        ep_loss, nb = 0.0, 0
        for start in range(0, len(x_tr), tcfg.batch_size):
            idx = perm[start : start + tcfg.batch_size]
            opt.zero_grad()
            logits = model(x_tr[idx], tau=tcfg.tau, training=True)
            loss = loss_fn(logits, y_tr[idx])
            loss.backward()
            opt.step()
            ep_loss += float(loss.detach())
            nb += 1
        losses.append(round(ep_loss / max(nb, 1), 4))

    model.eval()
    with torch.no_grad():
        val_acc = float((model(x_val, training=False).argmax(-1) == y_val).float().mean())
        tr_acc = float((model(x_tr, training=False).argmax(-1) == y_tr).float().mean())
        topk = router(x_val).topk(toy.top_k, dim=-1).indices
        util = [0] * toy.n_experts
        for row in topk.tolist():
            for e in row:
                util[e] += 1
    model.train()

    metrics = {
        "val_acc": round(val_acc, 4),
        "train_acc": round(tr_acc, 4),
        "params": sum(int(p.numel()) for p in router.parameters()),
        "epochs": tcfg.epochs,
        "losses": losses,
        "utilization": util,
        "gini": round(_gini(util), 4),
    }
    return router, metrics


def main() -> None:
    toy = ToyConfig()
    tcfg = TrainConfig()
    x, y = make_synthetic_clusters(
        toy.token_dim, toy.n_clusters, toy.n_per_cluster, toy.noise, toy.seed
    )
    n_val = int(len(x) * tcfg.val_fraction)
    x_val, y_val = x[:n_val], y[:n_val]
    x_tr, y_tr = x[n_val:], y[n_val:]

    q_router, q_metrics = train_capture("quantum", toy, tcfg, x_tr, y_tr, x_val, y_val)
    c_router, c_metrics = train_capture("classical", toy, tcfg, x_tr, y_tr, x_val, y_val)

    examples: list[dict[str, Any]] = []
    with torch.no_grad():
        for cluster in range(toy.n_clusters):
            mask = (y_val == cluster).nonzero(as_tuple=True)[0]
            if len(mask) == 0:
                continue
            tok = x_val[mask[0]].unsqueeze(0)
            qp = [round(p, 4) for p in q_router(tok)[0].tolist()]
            cp = [round(p, 4) for p in c_router(tok)[0].tolist()]
            qtop = sorted(torch.tensor(qp).topk(toy.top_k).indices.tolist())
            ctop = sorted(torch.tensor(cp).topk(toy.top_k).indices.tolist())
            examples.append(
                {
                    "id": f"token from cluster {cluster}",
                    "cluster": cluster,
                    "quantum": {"probs": qp, "top2": qtop},
                    "classical": {"probs": cp, "top2": ctop},
                }
            )

    payload = {
        "config": {
            "token_dim": toy.token_dim,
            "n_experts": toy.n_experts,
            "top_k": toy.top_k,
            "n_clusters": toy.n_clusters,
            "epochs": tcfg.epochs,
            "seed": tcfg.seed,
        },
        "quantum": q_metrics,
        "classical": c_metrics,
        "examples": examples,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {OUT}\n  quantum: val {q_metrics['val_acc']} ({q_metrics['params']}p) "
        f"gini {q_metrics['gini']} | classical: val {c_metrics['val_acc']} "
        f"({c_metrics['params']}p) gini {c_metrics['gini']} | {len(examples)} examples"
    )


if __name__ == "__main__":
    main()
