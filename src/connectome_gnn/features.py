"""Structural node features and adjacency normalisation (dense, plain NumPy/PyTorch)."""

from __future__ import annotations

import numpy as np
import torch

FEATURE_NAMES = (
    "chem_in_deg",
    "chem_out_deg",
    "gap_deg",
    "chem_in_w",
    "chem_out_w",
    "gap_w",
    "clustering",
)
DEGREE_COLS = [0, 1, 2]


def structural_features(chem: np.ndarray, gap: np.ndarray) -> np.ndarray:
    """Label-free features computed only from the wiring: log-degrees, log-weights, clustering."""
    b = chem > 0
    g = gap > 0
    u = b | b.T | g
    np.fill_diagonal(u, False)
    deg = u.sum(1).astype(np.float64)
    tri = np.einsum("ij,jk,ki->i", u.astype(np.float64), u.astype(np.float64), u.astype(np.float64))
    possible = deg * (deg - 1)
    clustering = np.divide(tri, possible, out=np.zeros_like(tri), where=possible > 0)
    cols = [
        np.log1p(b.sum(0)),
        np.log1p(b.sum(1)),
        np.log1p(g.sum(1)),
        np.log1p(chem.sum(0)),
        np.log1p(chem.sum(1)),
        np.log1p(gap.sum(1)),
    ]
    return np.column_stack([*cols, clustering]).astype(np.float32)


def standardize(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(0)) / (x.std(0) + 1e-8)


def normalize_sym(a: np.ndarray) -> torch.Tensor:
    """GCN propagation matrix ``D^-1/2 (A + I) D^-1/2`` of the symmetrised binary graph."""
    s = ((a > 0) | (a.T > 0)).astype(np.float32)
    s = s + np.eye(len(s), dtype=np.float32)
    d = s.sum(1) ** -0.5
    return torch.from_numpy(d[:, None] * s * d[None, :])


def normalize_row(a: np.ndarray) -> torch.Tensor:
    """Mean-aggregation matrix: each row sums to 1 (all-zero rows stay zero)."""
    s = (a > 0).astype(np.float32)
    d = s.sum(1, keepdims=True)
    return torch.from_numpy(np.divide(s, d, out=np.zeros_like(s), where=d > 0))


def prepare_adjacency(kind: str, chem: np.ndarray, gap: np.ndarray) -> list[torch.Tensor]:
    """Propagation matrices for a model kind.

    ``gcn``: one symmetrised matrix over all connections (Kipf & Welling).
    ``sage``: separate mean aggregators for incoming chemical, outgoing chemical and
    gap-junction neighbours (GraphSAGE with edge-type-specific weights).
    """
    if kind == "gcn":
        return [normalize_sym(chem + gap)]
    if kind == "sage":
        return [normalize_row(chem.T), normalize_row(chem), normalize_row(gap)]
    raise ValueError(f"unknown model kind {kind!r}")
