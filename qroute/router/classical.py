"""Classical MLP router baseline.

A small ``token_dim -> hidden -> n_experts`` MLP whose total parameter count is
chosen to be comparable to the quantum router's, so the toy comparison is fair.
Outputs a routing probability distribution over experts (softmax), matching the
quantum router's interface.
"""

from __future__ import annotations

import torch
from torch import nn


class ClassicalRouter(nn.Module):
    """MLP router: token -> ``n_experts`` routing probabilities."""

    def __init__(self, token_dim: int, n_experts: int = 8, hidden: int = 4, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.n_experts = n_experts
        self.net = nn.Sequential(
            nn.Linear(token_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, n_experts),
        )
        # Match the quantum router's float64 pipeline so both are interchangeable.
        self.double()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(batch, token_dim) -> (batch, n_experts)`` routing probabilities."""
        dtype = next(self.parameters()).dtype
        return torch.softmax(self.net(x.to(dtype)), dim=-1)

    def n_total_params(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())
