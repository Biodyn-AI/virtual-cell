import numpy as np
from scripts.response1079 import choose, credit, predict, signatures


def test_ties_score_chance():
    y=np.eye(4)
    assert credit(y,y)==1.
    assert credit(y,np.zeros_like(y))==.25


def test_disjoint_panels():
    panel=choose(np.ones(100),np.arange(100),10)
    assert len(set(panel))==20
    assert (panel[:10]%2==0).all() and (panel[10:]%2==1).all()


def test_signature_inclusion():
    entries=[dict(organism='human',geo_id='GSE1234',up_genes=[['A',.1]],down_genes=[['C',-.12]]),
             dict(organism='rat',geo_id='GSE1235',up_genes=[['B',.2]],down_genes=[])]
    x,groups=signatures(entries,['A','B','C'])
    np.testing.assert_array_equal(x,[[1,0,-1]])
    assert list(groups)==['GSE1234']


def test_visible_entries_only_change_imputation():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(90,36))
    groups=np.repeat(np.arange(30),3)
    z=rng.normal(size=(8,18))
    aux=np.sign(rng.normal(size=(30,36)))
    def trial(v):
        return predict(x,groups,groups,np.arange(8),np.arange(8),v,aux,np.arange(30))
    a,b=trial(z),trial(-z)
    for k in a[0]:
        np.testing.assert_allclose(a[0][k],b[0][k])
    assert not np.allclose(a[1]['joint'],b[1]['joint'])
