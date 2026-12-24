import pytest
import torch

from connectome_gnn.features import prepare_adjacency, standardize, structural_features
from connectome_gnn.models import GNN, DirectedLinkDecoder, LinkDecoder


@pytest.mark.parametrize("kind", ["gcn", "sage"])
def test_forward_shape_and_grad(cx, kind):
    x = torch.from_numpy(standardize(structural_features(cx.chem, cx.gap)))
    adjs = prepare_adjacency(kind, cx.chem, cx.gap)
    out = GNN(kind, x.shape[1], 8, 3)(x, adjs)
    assert out.shape == (cx.n, 3)
    out.sum().backward()


def test_unknown_kind_rejected():
    with pytest.raises(ValueError):
        GNN("gat", 4, 4, 2)


def test_decoder_is_symmetric():
    z = torch.randn(5, 4)
    dec = LinkDecoder(4)
    pairs = torch.tensor([[0, 3], [1, 2]])
    assert torch.allclose(dec(z, pairs), dec(z, pairs.flip(1)))


def test_directed_decoder_is_not_symmetric():
    torch.manual_seed(0)
    z = torch.randn(5, 4)
    dec = DirectedLinkDecoder(4)
    pairs = torch.tensor([[0, 3], [1, 2]])
    assert dec(z, pairs).shape == (2,)
    assert not torch.isclose(dec(z, pairs), dec(z, pairs.flip(1))).any()
