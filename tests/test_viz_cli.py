import json
import re

import numpy as np
import pytest

from connectome_gnn.cli import main
from connectome_gnn.plots import plot_results
from connectome_gnn.viz import export_html, force_layout


def test_force_layout_in_unit_square(cx):
    pos = force_layout(cx.union(), iters=50)
    assert pos.shape == (cx.n, 2) and pos.min() >= 0 and pos.max() <= 1 + 1e-9


def test_export_html_embeds_valid_json(cx, tmp_path):
    probs = np.full((cx.n, 3), 1 / 3, dtype=np.float32)
    out = export_html(cx, probs, tmp_path / "g.html")
    text = out.read_text(encoding="utf8")
    data = json.loads(re.search(r"const D=(\{.*?\}),NS=", text, re.S).group(1))
    assert len(data["nodes"]) == cx.n and "pred" in data["nodes"][0]
    assert "http://" not in text.replace("http://www.w3.org/2000/svg", "")


def test_export_html_without_predictions(cx, tmp_path):
    text = export_html(cx, None, tmp_path / "g.html").read_text(encoding="utf8")
    assert '"accuracy":null' in text


def test_plot_results_writes_png(tmp_path):
    node = {"A": {"macro_f1": (0.5, 0.1)}, "GCN": {"macro_f1": (0.7, 0.1)}}
    link = {"A": {"auc": (0.6, 0.1)}, "GCN": {"auc": (0.8, 0.1)}}
    assert plot_results(node, link, tmp_path / "r.png", 2).stat().st_size > 1000


@pytest.mark.parametrize(
    ("flags", "mode", "filename"),
    [
        ([], "undirected", "results.json"),
        (["--link-mode", "directed"], "directed", "results_directed.json"),
    ],
)
def test_cli_benchmark_link_modes(tmp_path, flags, mode, filename):
    args = ["--seeds", "1", "--epochs", "3", "--out", str(tmp_path), "--plot"]
    main(["--data-dir", "tests/fixtures", "benchmark", *args, str(tmp_path / "r.png"), *flags])
    saved = json.loads((tmp_path / filename).read_text(encoding="utf8"))
    assert saved["link_mode"] == mode and "GraphSAGE" in saved["link"]
    assert (tmp_path / "r.png").exists()


def test_cli_viz_end_to_end(tmp_path, capsys):
    out = tmp_path / "v.html"
    main(["--data-dir", "tests/fixtures", "viz", "--epochs", "5", "--out", str(out)])
    assert out.exists() and "wrote" in capsys.readouterr().out
