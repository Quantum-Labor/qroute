"""Differentiable top-k expert selection via Gumbel-softmax.

During training, selecting the top-``k`` experts is a hard, non-differentiable
argmax. We relax it with the Gumbel-softmax trick (Jang et al. 2017; Maddison et
al. 2017): add Gumbel noise to the routing logits and take a temperature-softened
softmax, applied ``k`` times with soft suppression of already-chosen experts. At
inference we switch to a hard top-k (optionally straight-through during training
so the forward pass is sparse but gradients still flow).
"""

from __future__ import annotations

import torch


def gumbel_noise(shape: torch.Size, device: torch.device, eps: float = 1e-10) -> torch.Tensor:
    u = torch.rand(shape, device=device)
    return -torch.log(-torch.log(u + eps) + eps)


def differentiable_topk(
    scores: torch.Tensor,
    k: int,
    tau: float = 1.0,
    hard: bool = False,
    training: bool = True,
) -> torch.Tensor:
    """Return routing weights ``(batch, n_experts)`` emphasising the top-``k``.

    ``scores`` is a routing probability distribution. The returned weights are
    non-negative and sum to 1 along the last dim.

    * ``training=False`` -- hard top-k: keep the k highest-scoring experts and
      renormalise their scores; the rest are zero.
    * ``training=True`` -- relaxed: ``k`` rounds of Gumbel-softmax with soft
      suppression of chosen experts. With ``hard=True`` the forward pass is the
      hard top-k mask but gradients use the soft weights (straight-through).
    """
    n = scores.shape[-1]
    if not 1 <= k <= n:
        raise ValueError(f"k={k} out of range [1, {n}]")
    logits = torch.log(scores + 1e-10)

    if not training:
        _, top_idx = torch.topk(scores, k, dim=-1)
        mask = torch.zeros_like(scores).scatter(-1, top_idx, 1.0)
        kept = scores * mask
        return kept / (kept.sum(dim=-1, keepdim=True) + 1e-10)

    noisy = logits + gumbel_noise(logits.shape, logits.device)
    suppress = torch.zeros_like(scores)
    accum = torch.zeros_like(scores)
    for _ in range(k):
        y = torch.softmax((noisy + suppress) / tau, dim=-1)
        accum = accum + y
        suppress = suppress + torch.log(1.0 - y + 1e-10)
    weights = accum / (accum.sum(dim=-1, keepdim=True) + 1e-10)

    if hard:
        _, top_idx = torch.topk(accum, k, dim=-1)
        hard_mask = torch.zeros_like(accum).scatter(-1, top_idx, 1.0) / k
        weights = (hard_mask - weights).detach() + weights
    return weights
