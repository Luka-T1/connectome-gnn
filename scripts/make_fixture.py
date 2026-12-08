#!/usr/bin/env python
"""Build the tiny offline test fixture: induced subgraph of the highest-degree neurons per type."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from connectome_gnn.data import CLASSES, build_connectome, load_connectome, write_connectome_csv

ROOT = Path(__file__).resolve().parents[1]


def main(per_class: int = 14) -> None:
    cx = load_connectome()
    deg = cx.union().sum(1)
    keep = []
    for c in range(len(CLASSES)):
        idx = np.where(cx.labels == c)[0]
        keep += [int(i) for i in idx[np.argsort(-deg[idx], kind="stable")][:per_class]]
    keep = sorted(keep)
    types = {cx.names[i]: CLASSES[cx.labels[i]] for i in keep}
    edges = []
    for i in keep:
        for j in keep:
            if cx.chem[i, j] > 0:
                edges.append((cx.names[i], cx.names[j], "chem", cx.chem[i, j]))
            if i < j and cx.gap[i, j] > 0:
                edges.append((cx.names[i], cx.names[j], "gap", cx.gap[i, j]))
    small = build_connectome(types, edges)
    write_connectome_csv(small, ROOT / "tests" / "fixtures")
    print(small.summary())


if __name__ == "__main__":
    main()
