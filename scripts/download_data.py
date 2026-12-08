#!/usr/bin/env python
"""Download the public C. elegans connectome tables and convert them to small CSVs.

Source: OpenWorm c302 ``CElegansNeuronTables.xls`` (MIT licensed), which tabulates the
hermaphrodite wiring of White et al. (1986) as updated by Varshney et al. (2011).
Output: ``data/raw/CElegansNeuronTables.xls`` (not committed) and the processed
``data/neurons.csv`` + ``data/edges.csv`` (a few tens of KB).

Requires ``pip install -e .[data]`` (xlrd, to read the legacy .xls format).
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

from connectome_gnn.data import (
    build_connectome,
    derive_types,
    edges_from_rows,
    write_connectome_csv,
)

URL = "https://raw.githubusercontent.com/openworm/c302/master/c302/CElegansNeuronTables.xls"
ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "data")
    ap.add_argument("--url", default=URL)
    args = ap.parse_args()

    import xlrd  # imported lazily so the rest of the package has no xls dependency

    raw = args.out / "raw" / "CElegansNeuronTables.xls"
    raw.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {args.url}")
    urllib.request.urlretrieve(args.url, raw)
    print(f"saved {raw} ({raw.stat().st_size / 1024:.0f} KiB)")

    wb = xlrd.open_workbook(raw)

    def rows(sheet: str) -> list[list]:
        s = wb.sheet_by_name(sheet)
        return [s.row_values(i) for i in range(1, s.nrows)]

    edge_rows = rows("Connectome")
    edges = edges_from_rows(edge_rows)
    neurons = {r[0] for r in edge_rows} | {r[1] for r in edge_rows}
    types = derive_types(
        neurons,
        sensory=(r[0] for r in rows("Sensory")),
        neuromuscular=(r[0] for r in rows("NeuronsToMuscle")),
    )
    cx = build_connectome(types, edges)
    write_connectome_csv(cx, args.out)
    print(cx.summary())
    print(f"wrote {args.out / 'neurons.csv'} and {args.out / 'edges.csv'}")


if __name__ == "__main__":
    main()
