"""Self-contained interactive HTML view of the connectome (no CDN, works offline)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .data import CLASSES, Connectome

COLORS = {"sensory": "#e8833a", "inter": "#4c9be8", "motor": "#59b36b"}


def force_layout(adj: np.ndarray, iters: int = 400, seed: int = 0) -> np.ndarray:
    """Fruchterman-Reingold layout scaled to the unit square."""
    n = len(adj)
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-0.5, 0.5, (n, 2))
    k = 1.0 / np.sqrt(n)
    a = (adj > 0).astype(float)
    t = 0.1
    for _ in range(iters):
        d = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(d, axis=-1) + 1e-6
        rep = (k * k / dist**2)[..., None] * d
        att = (a * dist / k)[..., None] * d / dist[..., None]
        disp = rep.sum(1) - att.sum(1) - 0.2 * pos
        length = np.linalg.norm(disp, axis=1, keepdims=True) + 1e-9
        pos += disp / length * np.minimum(length, t)
        t *= 0.99
    pos -= pos.min(0)
    return pos / max(pos.max(), 1e-9)


def _template() -> str:
    return (Path(__file__).parent / "templates" / "graph.html").read_text(encoding="utf8")


def export_html(
    cx: Connectome, probs: np.ndarray | None, path: str | Path, title: str = "C. elegans connectome"
) -> Path:
    """Write an interactive page: nodes coloured by true type, predicted type or correctness.

    ``probs`` are class probabilities ``(n, 3)`` (ideally out-of-fold); ``None`` hides prediction
    views.
    """
    pos = force_layout(cx.union())
    deg = cx.union().sum(1)
    nodes = []
    for i, name in enumerate(cx.names):
        d = {
            "id": name,
            "x": round(float(pos[i, 0]), 4),
            "y": round(float(pos[i, 1]), 4),
            "deg": int(deg[i]),
            "true": CLASSES[cx.labels[i]],
        }
        if probs is not None:
            d["pred"] = CLASSES[int(probs[i].argmax())]
            d["p"] = [round(float(v), 3) for v in probs[i]]
        nodes.append(d)
    edges = [[int(i), int(j), 0] for i, j in zip(*np.nonzero(cx.chem), strict=True)] + [
        [int(i), int(j), 1] for i, j in zip(*np.nonzero(np.triu(cx.gap)), strict=True)
    ]
    acc = float((probs.argmax(1) == cx.labels).mean()) if probs is not None else None
    payload = {
        "nodes": nodes,
        "edges": edges,
        "classes": list(CLASSES),
        "colors": COLORS,
        "accuracy": acc,
        "title": title,
    }
    html = _template().replace("__DATA__", json.dumps(payload, separators=(",", ":")))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf8")
    return path
