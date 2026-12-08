import numpy as np
import pytest
import torch

from connectome_gnn.features import (
    FEATURE_NAMES,
    normalize_row,
    normalize_sym,
    prepare_adjacency,
    standardize,
    structural_features,
)


def test_feature_shape_and_finite(cx):
    f = structural_features(cx.chem, cx.gap)
    assert f.shape == (cx.n, len(FEATURE_NAMES)) and np.isfinite(f).all()


def test_standardize_zero_mean_unit_std(cx):
    z = standardize(structural_features(cx.chem, cx.gap))
    assert np.allclose(z.mean(0), 0, atol=1e-5)
    assert np.allclose(z.std(0)[z.std(0) > 0.5], 1, atol=1e-3)


def test_clustering_of_triangle():
    a = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=np.float32)
    f = structural_features(np.zeros((3, 3), dtype=np.float32), a)
    assert np.allclose(f[:, -1], 1.0)


def test_normalize_sym_is_symmetric_with_self_loops(cx):
    p = normalize_sym(cx.chem + cx.gap)
    assert torch.allclose(p, p.T, atol=1e-6) and (p.diagonal() > 0).all()


def test_normalize_row_rows_sum_to_one_or_zero(cx):
    s = normalize_row(cx.chem).sum(1)
    assert torch.all((s.sub(1).abs() < 1e-5) | (s == 0))


def test_prepare_adjacency_counts(cx):
    assert len(prepare_adjacency("gcn", cx.chem, cx.gap)) == 1
    assert len(prepare_adjacency("sage", cx.chem, cx.gap)) == 3
    with pytest.raises(ValueError):
        prepare_adjacency("nope", cx.chem, cx.gap)
