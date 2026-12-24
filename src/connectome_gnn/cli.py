"""Command line interface: ``connectome-gnn benchmark`` and ``connectome-gnn viz``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import load_connectome
from .plots import plot_results
from .tasks import (
    LINK_MODES,
    TrainConfig,
    aggregate,
    node_oof_predictions,
    run_link_prediction,
    run_node_classification,
)
from .viz import export_html


def _table(title: str, res: dict, metrics: tuple[str, ...]) -> str:
    lines = [f"\n{title}", "-" * len(title)]
    for name, m in res.items():
        cells = "  ".join(f"{k}={m[k][0]:.3f}+/-{m[k][1]:.3f}" for k in metrics)
        lines.append(f"{name:<20} {cells}")
    return "\n".join(lines)


def cmd_benchmark(args: argparse.Namespace) -> None:
    cx = load_connectome(args.data_dir)
    print(cx.summary())
    seeds = range(args.seeds)
    cfg = TrainConfig(epochs=args.epochs)
    node = aggregate(run_node_classification(cx, seeds, cfg))
    link = aggregate(run_link_prediction(cx, seeds, cfg, mode=args.link_mode))
    directed = args.link_mode == "directed"
    suffix = "_directed" if directed else ""
    link_title = "Directed link prediction (10% val / 10% test ordered pairs)"
    if not directed:
        link_title = "Link prediction (10% val / 10% test pairs)"
    print(_table("Node classification (60/20/20 split)", node, ("acc", "macro_f1")))
    print(_table(link_title, link, ("auc", "ap")))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {"seeds": args.seeds, "link_mode": args.link_mode, "node": node, "link": link}
    json_path = out / f"results{suffix}.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf8")
    plot_path = args.plot or f"docs/assets/results{suffix}.png"
    plot_results(node, link, plot_path, args.seeds, directed=directed)
    print(f"\nwrote {json_path} and {plot_path}")


def cmd_viz(args: argparse.Namespace) -> None:
    cx = load_connectome(args.data_dir)
    probs = node_oof_predictions(
        cx, kind="sage", folds=5, seed=0, cfg=TrainConfig(epochs=args.epochs)
    )
    path = export_html(cx, probs, args.out)
    print(f"out-of-fold GraphSAGE accuracy {(probs.argmax(1) == cx.labels).mean():.3f}")
    print(f"wrote {path}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="connectome-gnn", description=__doc__)
    ap.add_argument("--data-dir", default=None, help="folder with neurons.csv/edges.csv")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark", help="run both tasks, print tables, save results + plot")
    b.add_argument("--seeds", type=int, default=5)
    b.add_argument("--epochs", type=int, default=200)
    b.add_argument("--out", default="results")
    b.add_argument(
        "--link-mode",
        choices=LINK_MODES,
        default="undirected",
        help="predict whether a pair is connected, or whether i -> j is a chemical synapse",
    )
    b.add_argument(
        "--plot",
        default=None,
        help="output png (default: docs/assets/results.png, or results_directed.png)",
    )
    b.set_defaults(func=cmd_benchmark)
    v = sub.add_parser("viz", help="export the interactive HTML graph")
    v.add_argument("--epochs", type=int, default=200)
    v.add_argument("--out", default="docs/assets/connectome.html")
    v.set_defaults(func=cmd_viz)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
