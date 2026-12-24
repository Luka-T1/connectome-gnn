import numpy as np
import pytest

from connectome_gnn.baselines import (
    adamic_adar,
    common_neighbors,
    directed_adamic_adar,
    directed_common_neighbors,
    directed_preferential_attachment,
    preferential_attachment,
)
from connectome_gnn.tasks import (
    TrainConfig,
    aggregate,
    node_oof_predictions,
    run_link_prediction,
    run_node_classification,
    sample_directed_negatives,
    sample_negatives,
    split_directed_links,
    split_links,
    split_nodes,
)

FAST = TrainConfig(hidden=8, epochs=15)


def test_node_split_is_disjoint_and_stratified(cx):
    tr, va, te = split_nodes(cx.labels, seed=0)
    assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
    assert len(tr) + len(va) + len(te) == cx.n
    assert set(cx.labels[te]) == {0, 1, 2}


def test_link_split_hides_heldout_pairs(cx):
    sp = split_links(cx, seed=1)
    u = cx.union()
    for p in (sp.val_pos, sp.test_pos):
        assert u[p[:, 0], p[:, 1]].all()
        assert not (sp.chem_train[p[:, 0], p[:, 1]] > 0).any()
        assert not (sp.gap_train[p[:, 1], p[:, 0]] > 0).any()
    for p in (sp.val_neg, sp.test_neg):
        assert not u[p[:, 0], p[:, 1]].any()
    assert len(sp.train_pos) + len(sp.val_pos) + len(sp.test_pos) == np.triu(u).sum()


def _as_set(pairs):
    return {(int(i), int(j)) for i, j in pairs}


@pytest.mark.parametrize("seed", range(5))
def test_directed_split_removes_only_the_heldout_direction(cx, seed):
    sp = split_directed_links(cx, seed)
    held = np.concatenate([sp.val_pos, sp.test_pos])
    assert (cx.chem[held[:, 0], held[:, 1]] > 0).all()
    assert not (sp.chem_train[held[:, 0], held[:, 1]] > 0).any()
    kept = np.ones_like(cx.chem, dtype=bool)
    kept[held[:, 0], held[:, 1]] = False
    assert np.array_equal(sp.chem_train[kept], cx.chem[kept])
    assert np.array_equal(sp.gap_train, cx.gap)
    assert _as_set(np.argwhere(sp.chem_train > 0)) == _as_set(sp.train_pos)


@pytest.mark.parametrize("seed", range(5))
def test_directed_negatives_are_valid_and_include_reversed_synapses(cx, seed):
    sp = split_directed_links(cx, seed)
    for pos, neg in ((sp.val_pos, sp.val_neg), (sp.test_pos, sp.test_neg)):
        assert len(neg) == len(pos)
        assert (neg[:, 0] != neg[:, 1]).all()
        assert not (cx.chem[neg[:, 0], neg[:, 1]] > 0).any()
        assert _as_set(neg) & _as_set(pos[:, ::-1])
    both = np.concatenate([sp.val_neg, sp.test_neg])
    assert len(_as_set(both)) == len(both)


def test_directed_training_negatives_avoid_known_synapses(cx):
    sp = split_directed_links(cx, 0)
    known = sp.chem_train > 0
    neg = sample_directed_negatives(sp.train_pos, cx.n, known, np.random.default_rng(0))
    assert len(neg) == len(sp.train_pos)
    assert not known[neg[:, 0], neg[:, 1]].any()
    assert _as_set(neg) & _as_set(sp.train_pos[:, ::-1])


def test_sample_negatives_avoid_forbidden():
    forb = np.zeros((6, 6), dtype=bool)
    forb[0, :] = True
    neg = sample_negatives(50, 6, forb, np.random.default_rng(0))
    assert (
        len(neg) == 50 and (neg[:, 0] != neg[:, 1]).all() and not forb[neg[:, 0], neg[:, 1]].any()
    )


def test_heuristics_on_path_graph():
    a = np.zeros((4, 4))
    for i in range(3):
        a[i, i + 1] = a[i + 1, i] = 1
    pairs = np.array([[0, 2], [0, 3]])
    assert list(common_neighbors(a, pairs)) == [1, 0]
    assert adamic_adar(a, pairs)[0] > adamic_adar(a, pairs)[1] == 0
    assert list(preferential_attachment(a, pairs)) == [2, 1]


def test_directed_heuristics_follow_edge_direction():
    a = np.zeros((4, 4))
    a[0, 1] = a[1, 2] = a[3, 2] = 1  # 0 -> 1 -> 2 <- 3
    pairs = np.array([[0, 2], [2, 0]])
    assert list(directed_common_neighbors(a, pairs)) == [1, 0]
    assert directed_adamic_adar(a, pairs) == pytest.approx([1 / np.log(2), 0])
    assert list(directed_preferential_attachment(a, pairs)) == [2, 0]


def test_node_classification_runs_and_beats_nothing_trivial(cx):
    res = aggregate(run_node_classification(cx, seeds=[0], cfg=FAST))
    assert {"Majority class", "GCN", "GraphSAGE", "LogReg (features)"} <= set(res)
    assert all(0 <= v["acc"][0] <= 1 for v in res.values())


def test_link_prediction_runs_with_valid_auc(cx):
    res = aggregate(run_link_prediction(cx, seeds=[0], cfg=FAST))
    assert {"GCN", "GraphSAGE", "Adamic-Adar"} <= set(res)
    assert all(0 <= v["auc"][0] <= 1 for v in res.values())


def test_directed_link_prediction_runs_with_valid_auc(cx):
    res = aggregate(run_link_prediction(cx, seeds=[0], cfg=FAST, mode="directed"))
    assert {"GCN", "GraphSAGE", "Adamic-Adar", "Adamic-Adar (undir.)"} <= set(res)
    assert all(0 <= v["auc"][0] <= 1 for v in res.values())


def test_unknown_link_mode_rejected(cx):
    with pytest.raises(ValueError, match="link mode"):
        run_link_prediction(cx, seeds=[0], cfg=FAST, mode="both")


def test_oof_predictions_are_probabilities(cx):
    p = node_oof_predictions(cx, folds=3, cfg=FAST)
    assert p.shape == (cx.n, 3) and np.allclose(p.sum(1), 1, atol=1e-5)
