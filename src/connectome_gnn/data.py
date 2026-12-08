"""Connectome container, CSV I/O and neuron-type derivation."""

from __future__ import annotations

import csv
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLASSES = ("sensory", "inter", "motor")
NEURONS_FILE = "neurons.csv"
EDGES_FILE = "edges.csv"


@dataclass
class Connectome:
    """A C. elegans connectome with two edge layers.

    Attributes:
        names: neuron names, length ``n``.
        chem: ``(n, n)`` directed chemical-synapse weights (``chem[i, j]``: i -> j).
        gap: ``(n, n)`` symmetric gap-junction weights.
        labels: ``(n,)`` integer neuron types, indices into :data:`CLASSES`.
    """

    names: list[str]
    chem: np.ndarray
    gap: np.ndarray
    labels: np.ndarray

    @property
    def n(self) -> int:
        return len(self.names)

    def union(self) -> np.ndarray:
        """Boolean symmetric adjacency of any connection, without self loops."""
        u = (self.chem > 0) | (self.chem.T > 0) | (self.gap > 0)
        np.fill_diagonal(u, False)
        return u

    def summary(self) -> str:
        counts = {c: int((self.labels == i).sum()) for i, c in enumerate(CLASSES)}
        return (
            f"{self.n} neurons, {int((self.chem > 0).sum())} chemical synapses, "
            f"{int(np.triu(self.gap > 0).sum())} gap junctions, types={counts}"
        )


def default_data_dir() -> Path:
    env = os.environ.get("CONNECTOME_GNN_DATA")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "data"


def build_connectome(
    types: dict[str, str], edges: Iterable[tuple[str, str, str, float]]
) -> Connectome:
    """Assemble a :class:`Connectome` from a type map and ``(pre, post, kind, weight)`` edges.

    Edges touching neurons absent from ``types`` and self loops are dropped. Gap
    junctions are symmetrised with ``max`` over both directions.
    """
    names = sorted(types)
    idx = {n: i for i, n in enumerate(names)}
    chem = np.zeros((len(names), len(names)), dtype=np.float32)
    gap = np.zeros_like(chem)
    for pre, post, kind, w in edges:
        if pre not in idx or post not in idx or pre == post:
            continue
        i, j = idx[pre], idx[post]
        if kind == "chem":
            chem[i, j] += w
        elif kind == "gap":
            gap[i, j] = gap[j, i] = max(gap[i, j], w)
        else:
            raise ValueError(f"unknown edge kind {kind!r}")
    labels = np.array([CLASSES.index(types[n]) for n in names], dtype=np.int64)
    return Connectome(names, chem, gap, labels)


def read_connectome_csv(directory: str | Path) -> Connectome:
    """Read ``neurons.csv`` (name,type) and ``edges.csv`` (pre,post,kind,weight)."""
    directory = Path(directory)
    with open(directory / NEURONS_FILE, newline="", encoding="utf8") as f:
        types = {r["name"]: r["type"] for r in csv.DictReader(f)}
    with open(directory / EDGES_FILE, newline="", encoding="utf8") as f:
        edges = [(r["pre"], r["post"], r["kind"], float(r["weight"])) for r in csv.DictReader(f)]
    return build_connectome(types, edges)


def write_connectome_csv(cx: Connectome, directory: str | Path) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / NEURONS_FILE, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["name", "type"])
        for name, lab in zip(cx.names, cx.labels, strict=True):
            w.writerow([name, CLASSES[lab]])
    with open(directory / EDGES_FILE, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["pre", "post", "kind", "weight"])
        for i, j in zip(*np.nonzero(cx.chem), strict=True):
            w.writerow([cx.names[i], cx.names[j], "chem", int(cx.chem[i, j])])
        for i, j in zip(*np.nonzero(np.triu(cx.gap)), strict=True):
            w.writerow([cx.names[i], cx.names[j], "gap", int(cx.gap[i, j])])


def load_connectome(directory: str | Path | None = None) -> Connectome:
    """Load the processed connectome (default: ``<repo>/data``, see ``scripts/download_data.py``)."""
    directory = Path(directory) if directory else default_data_dir()
    if not (directory / EDGES_FILE).exists():
        raise FileNotFoundError(
            f"No connectome in {directory}. Run `python scripts/download_data.py` "
            "or pass a directory (e.g. tests/fixtures)."
        )
    return read_connectome_csv(directory)


def derive_types(
    neurons: Iterable[str], sensory: Iterable[str], neuromuscular: Iterable[str]
) -> dict[str, str]:
    """Rule-based neuron type: sensory list first, then neuromuscular output, else inter.

    ``sensory`` is the c302 "Sensory" sheet; ``neuromuscular`` are neurons with at least one
    neuron-to-muscle synapse in the c302 "NeuronsToMuscle" sheet.
    """
    sensory, neuromuscular = set(sensory), set(neuromuscular)
    return {
        n: "sensory" if n in sensory else "motor" if n in neuromuscular else "inter"
        for n in neurons
    }


def edges_from_rows(rows: Sequence[Sequence]) -> list[tuple[str, str, str, float]]:
    """Convert c302 ``Connectome`` sheet rows (origin, target, type, n) to edge tuples."""
    kinds = {"Send": "chem", "GapJunction": "gap"}
    return [(r[0], r[1], kinds[r[2]], float(r[3])) for r in rows if r[2] in kinds]
