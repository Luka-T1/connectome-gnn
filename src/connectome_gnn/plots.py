"""Result figure for the README."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = {"baseline": "#9aa5b5", "gnn": "#2f6fd6"}


def plot_results(
    node: dict, link: dict, path: str | Path, n_seeds: int, directed: bool = False
) -> Path:
    """Side-by-side bar charts (mean +/- std over seeds) for both tasks."""
    link_title = "Held-out synapse direction" if directed else "Held-out synapse prediction"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, res, metric, title in (
        (axes[0], node, "macro_f1", "Neuron type (sensory / inter / motor): macro-F1"),
        (axes[1], link, "auc", f"{link_title}: ROC-AUC"),
    ):
        names = list(res)
        means = [res[m][metric][0] for m in names]
        stds = [res[m][metric][1] for m in names]
        colors = [
            PALETTE["gnn"] if m in ("GCN", "GraphSAGE") else PALETTE["baseline"] for m in names
        ]
        ax.barh(names, means, xerr=stds, color=colors, capsize=3)
        ax.set_xlim(0, 1)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10)
        for y, (m, s) in enumerate(zip(means, stds, strict=True)):
            ax.text(min(m + s + 0.01, 0.93), y, f"{m:.3f}", va="center", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"connectome-gnn on the C. elegans connectome (mean +/- std, {n_seeds} seeds)")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
