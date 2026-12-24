"""GCN and GraphSAGE in plain PyTorch on dense propagation matrices."""

from __future__ import annotations

import torch
from torch import nn


class GraphLayer(nn.Module):
    """``h' = [W_self h] + sum_r W_r (P_r h)`` for propagation matrices ``P_r``.

    GCN: one relation, no separate self weight (self loops live inside ``P``).
    GraphSAGE: several mean-aggregation relations plus a separate self weight.
    """

    def __init__(self, in_dim: int, out_dim: int, n_rel: int, self_weight: bool):
        super().__init__()
        self.rel = nn.ModuleList(nn.Linear(in_dim, out_dim, bias=False) for _ in range(n_rel))
        self.self_lin = nn.Linear(in_dim, out_dim, bias=False) if self_weight else None
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, h: torch.Tensor, adjs: list[torch.Tensor]) -> torch.Tensor:
        out = self.bias + sum(lin(p @ h) for lin, p in zip(self.rel, adjs, strict=True))
        if self.self_lin is not None:
            out = out + self.self_lin(h)
        return out


class GNN(nn.Module):
    """Stack of :class:`GraphLayer` (``kind`` = ``"gcn"`` or ``"sage"``)."""

    def __init__(
        self,
        kind: str,
        in_dim: int,
        hidden: int,
        out_dim: int,
        n_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        if kind not in {"gcn", "sage"}:
            raise ValueError(f"unknown model kind {kind!r}")
        self.kind = kind
        n_rel = 1 if kind == "gcn" else 3
        dims = [in_dim] + [hidden] * (n_layers - 1) + [out_dim]
        self.layers = nn.ModuleList(
            GraphLayer(a, b, n_rel, self_weight=kind == "sage")
            for a, b in zip(dims, dims[1:], strict=False)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adjs: list[torch.Tensor]) -> torch.Tensor:
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(self.dropout(h), adjs)
            if i < len(self.layers) - 1:
                h = torch.relu(h)
        return h


class LinkDecoder(nn.Module):
    """Symmetric pair scorer: ``w . (z_u * z_v) + b``."""

    def __init__(self, dim: int):
        super().__init__()
        self.lin = nn.Linear(dim, 1)

    def forward(self, z: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
        return self.lin(z[pairs[:, 0]] * z[pairs[:, 1]]).squeeze(-1)


class DirectedLinkDecoder(nn.Module):
    """Asymmetric scorer for ordered pairs ``(i, j)``: ``z_i^T W z_j + b``."""

    def __init__(self, dim: int):
        super().__init__()
        self.bilinear = nn.Bilinear(dim, dim, 1)

    def forward(self, z: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
        return self.bilinear(z[pairs[:, 0]], z[pairs[:, 1]]).squeeze(-1)
