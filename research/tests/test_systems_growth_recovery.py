"""Small independent checks before non-synthetic study 877 reads."""
import numpy as np
import pandas as pd
import pytest
import torch

from scripts import systems_growth_recovery as net


def roster():
    return pd.DataFrame(dict(site=['FF']*4+['FG'], experiment=[1,1,1,1,1],
        line=list('aabca'), date=[2]*5, pair=list('ABBCA'), plate=[1,1,1,2,1]))


def test_sets():
    rows = roster()
    graph = net.Graph(rows)
    z = torch.tensor([[2.], [6.], [10.], [20.], [500.]])
    out = graph.exact(z)
    expected = [[8,1,6,1,0,0],[6,1,2,1,10,1],[4,1,0,0,6,1],[0]*6,[0]*6]
    np.testing.assert_array_equal(out, expected)
    ids = np.repeat(np.arange(5), 500)
    members, masks = graph.sample(ids, np.random.default_rng(42))
    for j, keys in enumerate(net.KEYS):
        for i in np.unique(ids):
            peers = set(rows.index[rows[keys].eq(rows.loc[i,keys]).all(axis=1)]) - {i}
            assert (masks[ids==i,j] == bool(peers)).all()
            if peers:
                assert set(members[ids==i,j].ravel()) == peers
    z[0] = 100
    np.testing.assert_array_equal(graph.exact(z)[0], expected[0])


def test_roster_overlap():
    d = roster().iloc[:1]
    q = d.assign(plate=2, pair='X')
    net.separate(d, q)
    for overlap in (q.assign(plate=1), q.assign(pair='A')):
        with pytest.raises(ValueError):
            net.separate(d, overlap)


def test_train():
    rng = np.random.default_rng(7)
    graph = net.Graph(roster())
    x = rng.normal(size=(5,88))
    y = rng.normal(size=5)
    w = np.ones(5)/5
    def run(communicate):
        return net.train(x,y,w,graph,x,graph,communicate,3,steps=4,tail=2,every=1,batch=10)
    g = run(True)
    assert g.shape == (5,) and np.all(np.isfinite(g))
    np.testing.assert_array_equal(g,run(True))
    assert np.max(abs(g-run(False))) > 1.e-6
