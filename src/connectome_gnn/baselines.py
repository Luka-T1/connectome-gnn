"""Non-neural baselines: link-prediction heuristics computed on a (training) graph."""

from __future__ import annotations

import numpy as np


def _binary(a: np.ndarray) -> np.ndarray:
    b = ((a > 0) | (a.T > 0)).astype(np.float64)
    np.fill_diagonal(b, 0)
    return b


def preferential_attachment(a: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    d = _binary(a).sum(1)
    return d[pairs[:, 0]] * d[pairs[:, 1]]


def common_neighbors(a: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    b = _binary(a)
    return (b @ b)[pairs[:, 0], pairs[:, 1]]


def adamic_adar(a: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    b = _binary(a)
    w = 1.0 / np.log(np.maximum(b.sum(1), 2.0))
    return ((b * w) @ b)[pairs[:, 0], pairs[:, 1]]


def _binary_directed(a: np.ndarray) -> np.ndarray:
    b = (a > 0).astype(np.float64)
    np.fill_diagonal(b, 0)
    return b


def directed_preferential_attachment(a: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """``out_degree(i) * in_degree(j)`` for ordered pairs ``(i, j)``."""
    b = _binary_directed(a)
    return b.sum(1)[pairs[:, 0]] * b.sum(0)[pairs[:, 1]]


def directed_common_neighbors(a: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Number of directed two-step paths ``i -> k -> j``."""
    b = _binary_directed(a)
    return (b @ b)[pairs[:, 0], pairs[:, 1]]


def directed_adamic_adar(a: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Two-step paths ``i -> k -> j``, each weighted by ``1 / log(in + out degree of k)``."""
    b = _binary_directed(a)
    w = 1.0 / np.log(np.maximum(b.sum(0) + b.sum(1), 2.0))
    return ((b * w) @ b)[pairs[:, 0], pairs[:, 1]]


LINK_HEURISTICS = {
    "Pref. attachment": preferential_attachment,
    "Common neighbors": common_neighbors,
    "Adamic-Adar": adamic_adar,
}

# The undirected Adamic-Adar score is kept as a reference: it cannot tell i -> j from j -> i.
DIRECTED_LINK_HEURISTICS = {
    "Pref. attachment": directed_preferential_attachment,
    "Common neighbors": directed_common_neighbors,
    "Adamic-Adar": directed_adamic_adar,
    "Adamic-Adar (undir.)": adamic_adar,
}
