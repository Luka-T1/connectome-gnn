"""Generate docs/assets/social-preview.png (1280x640) for the repository."""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

NAME = "connectome-gnn"
DESCRIPTION = (
    "Graph neural networks on the C. elegans connectome: neuron-type classification "
    "and synapse prediction."
)
BG = "#0d1117"
FG = "#e6edf3"
MUTED = "#8b949e"
# Same colours as the interactive viewer in src/connectome_gnn/viz.py.
COLORS = {"sensory": "#e8833a", "inter": "#4c9be8", "motor": "#59b36b"}

OUT = Path(__file__).resolve().parent.parent / "docs" / "assets" / "social-preview.png"


def draw_neurons(ax: plt.Axes, seed: int = 7) -> None:
    """A small neuron graph: sensory -> inter -> motor chemical synapses plus gap junctions."""
    rng = np.random.default_rng(seed)
    counts = {"sensory": 7, "inter": 11, "motor": 8}
    centres = {"sensory": (1.6, 3.0), "inter": (5.0, 3.0), "motor": (8.4, 3.0)}
    spread = {"sensory": (0.7, 2.0), "inter": (1.1, 2.2), "motor": (0.7, 2.0)}
    pos, kind = [], []
    for name, n in counts.items():
        cx, cy = centres[name]
        sx, sy = spread[name]
        pts = np.column_stack([rng.normal(cx, sx / 2, n), np.linspace(cy - sy, cy + sy, n)])
        pts[:, 0] += rng.uniform(-0.25, 0.25, n)
        pos.extend(pts)
        kind.extend([name] * n)
    pos = np.array(pos)
    idx = {name: [i for i, k in enumerate(kind) if k == name] for name in counts}

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.set_aspect("equal")
    ax.axis("off")

    def connect(src: list[int], dst: list[int], p: float, color: str, style: str, alpha: float):
        for i in src:
            for j in dst:
                if i != j and rng.random() < p:
                    ax.annotate(
                        "",
                        xy=pos[j],
                        xytext=pos[i],
                        arrowprops={
                            "arrowstyle": "-|>" if style == "-" else "-",
                            "color": color,
                            "alpha": alpha,
                            "lw": 1.1,
                            "linestyle": style,
                            "shrinkA": 6,
                            "shrinkB": 6,
                            "mutation_scale": 9,
                            "connectionstyle": "arc3,rad=0.08",
                        },
                        zorder=1,
                    )

    connect(idx["sensory"], idx["inter"], 0.28, COLORS["sensory"], "-", 0.55)
    connect(idx["inter"], idx["inter"], 0.12, COLORS["inter"], "-", 0.5)
    connect(idx["inter"], idx["motor"], 0.28, COLORS["motor"], "-", 0.55)
    connect(idx["motor"], idx["motor"], 0.1, MUTED, "--", 0.6)

    for name, ids in idx.items():
        ax.scatter(
            pos[ids, 0], pos[ids, 1], s=170, color=COLORS[name], edgecolor=BG, linewidth=2, zorder=3
        )
        ax.text(
            centres[name][0],
            0.1,
            name,
            ha="center",
            va="center",
            color=COLORS[name],
            fontsize=12,
            family="monospace",
        )


def main() -> None:
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor=BG)
    fig.text(0.06, 0.80, NAME, color=FG, fontsize=50, fontweight="bold", va="center")
    fig.add_artist(
        FancyBboxPatch(
            (0.062, 0.675),
            0.07,
            0.008,
            boxstyle="square,pad=0",
            transform=fig.transFigure,
            facecolor=COLORS["inter"],
            edgecolor="none",
        )
    )
    fig.text(
        0.06,
        0.58,
        "\n".join(textwrap.wrap(DESCRIPTION.replace("C. ", "C. "), 34)),
        color=MUTED,
        fontsize=19,
        va="top",
        linespacing=1.45,
    )
    ax = fig.add_axes([0.46, 0.03, 0.52, 0.62])
    draw_neurons(ax)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=100, facecolor=BG)
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
