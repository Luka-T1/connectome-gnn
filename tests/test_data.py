import numpy as np
import pytest

from connectome_gnn.data import (
    CLASSES,
    build_connectome,
    derive_types,
    edges_from_rows,
    load_connectome,
    read_connectome_csv,
    write_connectome_csv,
)


def test_fixture_loads(cx):
    assert cx.n == 42
    assert cx.chem.shape == cx.gap.shape == (42, 42)
    assert set(np.unique(cx.labels)) == {0, 1, 2}


def test_gap_junctions_symmetric_and_no_self_loops(cx):
    assert np.array_equal(cx.gap, cx.gap.T)
    assert np.all(np.diag(cx.chem) == 0) and np.all(np.diag(cx.gap) == 0)


def test_union_is_symmetric_boolean(cx):
    u = cx.union()
    assert u.dtype == bool and np.array_equal(u, u.T) and not u.diagonal().any()


def test_csv_roundtrip(cx, tmp_path):
    write_connectome_csv(cx, tmp_path)
    back = read_connectome_csv(tmp_path)
    assert back.names == cx.names
    assert np.array_equal(back.chem, cx.chem) and np.array_equal(back.gap, cx.gap)
    assert np.array_equal(back.labels, cx.labels)


def test_missing_data_dir_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data"):
        load_connectome(tmp_path)


def test_derive_types_priority():
    t = derive_types(["A", "B", "C"], sensory=["A"], neuromuscular=["A", "B"])
    assert t == {"A": "sensory", "B": "motor", "C": "inter"}


def test_build_drops_unknown_and_self_edges():
    cx = build_connectome(
        {"A": "sensory", "B": "inter"},
        [("A", "B", "chem", 2), ("A", "A", "chem", 1), ("A", "Z", "chem", 1), ("A", "B", "gap", 3)],
    )
    assert cx.chem.sum() == 2 and cx.gap[0, 1] == cx.gap[1, 0] == 3
    assert CLASSES[cx.labels[0]] == "sensory"


def test_edges_from_rows_filters_kinds():
    rows = [["A", "B", "Send", 2], ["A", "B", "GapJunction", 1], ["A", "B", "Other", 1]]
    assert edges_from_rows(rows) == [("A", "B", "chem", 2.0), ("A", "B", "gap", 1.0)]
