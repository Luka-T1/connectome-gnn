"""Node classification and link prediction experiments (GNNs vs baselines)."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.nn import functional as F

from .baselines import LINK_HEURISTICS
from .data import Connectome
from .features import DEGREE_COLS, prepare_adjacency, standardize, structural_features
from .models import GNN, LinkDecoder


@dataclass
class TrainConfig:
    hidden: int = 32
    layers: int = 2
    dropout: float = 0.3
    lr: float = 0.01
    weight_decay: float = 5e-4
    epochs: int = 200


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- node classification


def split_nodes(labels: np.ndarray, seed: int, val: float = 0.2, test: float = 0.2):
    """Stratified train/val/test node indices."""
    idx = np.arange(len(labels))
    rest, te = train_test_split(idx, test_size=test, stratify=labels, random_state=seed)
    tr, va = train_test_split(
        rest, test_size=val / (1 - test), stratify=labels[rest], random_state=seed
    )
    return tr, va, te


def _train_node_gnn(kind, x, adjs, y, tr, va, cfg: TrainConfig) -> GNN:
    model = GNN(kind, x.shape[1], cfg.hidden, int(y.max()) + 1, cfg.layers, cfg.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best, best_state = (-1.0, 0.0), None
    for _ in range(cfg.epochs):
        model.train()
        opt.zero_grad()
        F.cross_entropy(model(x, adjs)[tr], y[tr]).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            out = model(x, adjs)[va]
            score = (
                (out.argmax(1) == y[va]).float().mean().item(),
                -F.cross_entropy(out, y[va]).item(),
            )
        if score > best:
            best, best_state = score, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval()


def _node_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "acc": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def run_node_classification(
    cx: Connectome, seeds=range(5), cfg: TrainConfig | None = None
) -> dict[str, list[dict[str, float]]]:
    """Accuracy / macro-F1 on a stratified 60/20/20 split per seed."""
    cfg = cfg or TrainConfig()
    x_np = standardize(structural_features(cx.chem, cx.gap))
    x, y = torch.from_numpy(x_np), torch.from_numpy(cx.labels)
    res: dict[str, list] = {}
    for seed in seeds:
        set_seed(seed)
        tr, va, te = split_nodes(cx.labels, seed)
        yt = cx.labels[te]
        majority = np.bincount(cx.labels[tr]).argmax()
        res.setdefault("Majority class", []).append(_node_metrics(yt, np.full_like(yt, majority)))
        for name, cols in (("LogReg (degrees)", DEGREE_COLS), ("LogReg (features)", slice(None))):
            clf = LogisticRegression(max_iter=2000).fit(x_np[tr][:, cols], cx.labels[tr])
            res.setdefault(name, []).append(_node_metrics(yt, clf.predict(x_np[te][:, cols])))
        for kind, name in (("gcn", "GCN"), ("sage", "GraphSAGE")):
            adjs = prepare_adjacency(kind, cx.chem, cx.gap)
            model = _train_node_gnn(kind, x, adjs, y, tr, va, cfg)
            with torch.no_grad():
                pred = model(x, adjs)[te].argmax(1).numpy()
            res.setdefault(name, []).append(_node_metrics(yt, pred))
    return res


def node_oof_predictions(
    cx: Connectome,
    kind: str = "sage",
    folds: int = 5,
    seed: int = 0,
    cfg: TrainConfig | None = None,
) -> np.ndarray:
    """Out-of-fold class probabilities ``(n, 3)``: every neuron predicted by a model that never
    saw its label during training or early stopping."""
    cfg = cfg or TrainConfig()
    x = torch.from_numpy(standardize(structural_features(cx.chem, cx.gap)))
    y = torch.from_numpy(cx.labels)
    adjs = prepare_adjacency(kind, cx.chem, cx.gap)
    probs = np.zeros((cx.n, int(cx.labels.max()) + 1), dtype=np.float32)
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for tr_all, te in skf.split(np.zeros(cx.n), cx.labels):
        set_seed(seed)
        tr, va = train_test_split(
            tr_all, test_size=0.15, stratify=cx.labels[tr_all], random_state=seed
        )
        model = _train_node_gnn(kind, x, adjs, y, tr, va, cfg)
        with torch.no_grad():
            probs[te] = torch.softmax(model(x, adjs)[te], 1).numpy()
    return probs


# ------------------------------------------------------------------------------ link prediction


@dataclass
class LinkSplit:
    train_pos: np.ndarray
    val_pos: np.ndarray
    test_pos: np.ndarray
    val_neg: np.ndarray
    test_neg: np.ndarray
    chem_train: np.ndarray
    gap_train: np.ndarray


def split_links(cx: Connectome, seed: int, val: float = 0.1, test: float = 0.1) -> LinkSplit:
    """Hold out undirected neuron pairs (chemical and/or gap connected) and matching negatives.

    Held-out pairs are removed from *both* edge layers, so nothing about them reaches the
    message-passing graph or the features. Negatives are pairs unconnected in the full graph.
    """
    rng = np.random.default_rng(seed)
    u = cx.union()
    iu = np.triu_indices(cx.n, 1)
    connected = u[iu]
    pos = np.stack([iu[0][connected], iu[1][connected]], 1)
    neg = np.stack([iu[0][~connected], iu[1][~connected]], 1)
    pos = pos[rng.permutation(len(pos))]
    n_val, n_test = round(len(pos) * val), round(len(pos) * test)
    neg = neg[rng.choice(len(neg), n_val + n_test, replace=False)]
    val_pos, test_pos, train_pos = pos[:n_val], pos[n_val : n_val + n_test], pos[n_val + n_test :]
    held = np.concatenate([val_pos, test_pos])
    chem, gap = cx.chem.copy(), cx.gap.copy()
    for m in (chem, gap):
        m[held[:, 0], held[:, 1]] = 0
        m[held[:, 1], held[:, 0]] = 0
    return LinkSplit(train_pos, val_pos, test_pos, neg[:n_val], neg[n_val:], chem, gap)


def sample_negatives(n: int, n_nodes: int, forbidden: np.ndarray, rng) -> np.ndarray:
    """``n`` random off-diagonal pairs not marked in the boolean matrix ``forbidden``."""
    out = np.empty((0, 2), dtype=np.int64)
    while len(out) < n:
        cand = rng.integers(0, n_nodes, (2 * n, 2))
        ok = (cand[:, 0] != cand[:, 1]) & ~forbidden[cand[:, 0], cand[:, 1]]
        out = np.concatenate([out, cand[ok]])
    return out[:n]


def _link_metrics(pos_score, neg_score) -> dict[str, float]:
    y = np.r_[np.ones(len(pos_score)), np.zeros(len(neg_score))]
    s = np.r_[pos_score, neg_score]
    return {"auc": float(roc_auc_score(y, s)), "ap": float(average_precision_score(y, s))}


def _pair_features(f: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    a, b = f[pairs[:, 0]], f[pairs[:, 1]]
    return np.concatenate([a * b, np.abs(a - b), a + b], 1)


def _train_link_gnn(
    kind, x, adjs, sp: LinkSplit, n, cfg: TrainConfig, rng
) -> tuple[GNN, LinkDecoder]:
    enc = GNN(kind, x.shape[1], cfg.hidden, cfg.hidden, cfg.layers, cfg.dropout)
    dec = LinkDecoder(cfg.hidden)
    params = list(enc.parameters()) + list(dec.parameters())
    opt = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    train_mask = np.zeros((n, n), dtype=bool)
    train_mask[sp.train_pos[:, 0], sp.train_pos[:, 1]] = True
    train_mask |= train_mask.T
    pos = torch.from_numpy(sp.train_pos)
    vp, vn = torch.from_numpy(sp.val_pos), torch.from_numpy(sp.val_neg)
    best, best_state = -1.0, None
    for _ in range(cfg.epochs):
        enc.train()
        neg = torch.from_numpy(sample_negatives(len(pos), n, train_mask, rng))
        opt.zero_grad()
        z = enc(x, adjs)
        logits = torch.cat([dec(z, pos), dec(z, neg)])
        target = torch.cat([torch.ones(len(pos)), torch.zeros(len(neg))])
        F.binary_cross_entropy_with_logits(logits, target).backward()
        opt.step()
        enc.eval()
        with torch.no_grad():
            z = enc(x, adjs)
            auc = _link_metrics(dec(z, vp).numpy(), dec(z, vn).numpy())["auc"]
        if auc > best:
            best, best_state = (
                auc,
                (copy.deepcopy(enc.state_dict()), copy.deepcopy(dec.state_dict())),
            )
    enc.load_state_dict(best_state[0])
    dec.load_state_dict(best_state[1])
    return enc.eval(), dec.eval()


def run_link_prediction(
    cx: Connectome, seeds=range(5), cfg: TrainConfig | None = None
) -> dict[str, list[dict[str, float]]]:
    """ROC-AUC / AP of held-out synapse prediction (10% val, 10% test pairs, 1:1 negatives)."""
    cfg = cfg or TrainConfig()
    res: dict[str, list] = {}
    for seed in seeds:
        set_seed(seed)
        rng = np.random.default_rng(seed)
        sp = split_links(cx, seed)
        a_train = sp.chem_train + sp.gap_train
        tp, tn = sp.test_pos, sp.test_neg
        for name, fn in LINK_HEURISTICS.items():
            res.setdefault(name, []).append(_link_metrics(fn(a_train, tp), fn(a_train, tn)))
        f = standardize(structural_features(sp.chem_train, sp.gap_train))
        forbidden = np.zeros((cx.n, cx.n), dtype=bool)
        forbidden[sp.train_pos[:, 0], sp.train_pos[:, 1]] = True
        forbidden |= forbidden.T
        tr_neg = sample_negatives(len(sp.train_pos), cx.n, forbidden, rng)
        xtr = _pair_features(f, np.concatenate([sp.train_pos, tr_neg]))
        ytr = np.r_[np.ones(len(sp.train_pos)), np.zeros(len(tr_neg))]
        clf = LogisticRegression(max_iter=2000).fit(xtr, ytr)
        res.setdefault("LogReg (features)", []).append(
            _link_metrics(
                clf.decision_function(_pair_features(f, tp)),
                clf.decision_function(_pair_features(f, tn)),
            )
        )
        x = torch.from_numpy(f)
        for kind, name in (("gcn", "GCN"), ("sage", "GraphSAGE")):
            adjs = prepare_adjacency(kind, sp.chem_train, sp.gap_train)
            enc, dec = _train_link_gnn(kind, x, adjs, sp, cx.n, cfg, rng)
            with torch.no_grad():
                z = enc(x, adjs)
                s_pos = dec(z, torch.from_numpy(tp)).numpy()
                s_neg = dec(z, torch.from_numpy(tn)).numpy()
            res.setdefault(name, []).append(_link_metrics(s_pos, s_neg))
    return res


def aggregate(res: dict[str, list[dict[str, float]]]) -> dict[str, dict[str, tuple[float, float]]]:
    """Mean and std (over seeds) of every metric for every model."""
    return {
        m: {
            k: (float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs])))
            for k in runs[0]
        }
        for m, runs in res.items()
    }


__all__ = [
    "TrainConfig",
    "aggregate",
    "node_oof_predictions",
    "run_link_prediction",
    "run_node_classification",
    "split_links",
    "split_nodes",
]
