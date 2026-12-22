"""Empirical stain law, conditional exclusion and competition checks."""
import numpy as np
from scipy.stats import rankdata

from scripts import systems_protein_costain as m
from scripts import systems_protein_costain_score as score


def test_tilt_against_reference_row_oracle():
    rng = np.random.default_rng(92)
    y = rng.integers(0,6,(32,6))
    y[:,2] = 4
    b = y>1
    r = (rankdata(y,axis=0)-.5)/32
    p = rng.random((23,6))
    total,extra = m.effects(b,r,p)
    for k in range(6):
        def expected(indices):
            w = np.exp(6*(p[:,indices]-.5)@b[:,indices].T)
            if np.unique(b[:,k]).size==1:
                return np.zeros(len(p))
            delta = r[b[:,k],k].mean()-r[~b[:,k],k].mean()
            return delta*((w@b[:,k])/w.sum(1)-b[:,k].mean())
        others = [j for j in range(6) if j!=k]
        np.testing.assert_allclose(total[:,k],sum(expected([j]) for j in others),atol=2e-14)
        np.testing.assert_allclose(total[:,k]+extra[:,k]/3,expected(others),atol=2e-14)
        changed = p.copy()
        changed[:,k] = 0.
        np.testing.assert_allclose(m.effects(b,r,changed)[:,:,k],np.stack([total,extra])[:,:,k],atol=2e-14)


def test_independent_laws_and_degenerate_columns():
    b = ((np.arange(64)[:,None]>>np.arange(6))%2).astype(bool)
    x = m.effects(b,b.astype(float),np.random.default_rng(4).random((32,6)))
    np.testing.assert_allclose(x,0.,atol=1.e-13)


def test_peer_and_person_isolation():
    rng = np.random.default_rng(87)
    y = rng.integers(0,7,(5,128,6))
    p = rng.random((143,6))
    a = m.features(y,0,p)
    assert a.shape==(24,143,6)
    np.testing.assert_allclose(a.mean(1),0.,atol=2.e-15)
    y[0] = 0
    b = m.features(y,0,p)
    np.testing.assert_array_equal(a[6:12],b[6:12])
    assert abs(a[:6]-b[:6]).max()>.01
    np.testing.assert_allclose(b[:6],0.,atol=1e-14)


def test_design_and_labels():
    rng = np.random.default_rng(73)
    x,y = rng.normal(size=(310,11,6)),rng.random((11,6))
    g = m.products(x,y)
    for j in [0,214,215,284,285,286,309]:
        v = x[j]-y if (j<215 or j==285) else x[j]
        np.testing.assert_allclose(g[j,j],np.mean(v**2))
    choices = {k:(ids[:n].tolist(),ids[n:].tolist()) for k,ids,n in m.selections()}
    assert list(choices)==list(m.MODES)
    assert choices['no_direct'][0]==list(range(215))
    assert choices['no_stain'][1]==list(range(215,285))
    assert choices['pair'][1][-6:]==list(range(286,298,2))
    assert choices['displaced'][1][-12:]==list(range(298,310))
    assert choices['detect'][1][-4:]==[286,287,292,293]

def test_field_and_no_qualification_on_a_single_site():
    methods = [*m.prior.PUBLIC,*m.prior.CONVENTIONAL]
    methods += ['old'+str(k) for k in range(303-len(methods))]
    labels,_,groups = score.fields(methods+m.NAMES)
    assert len(labels)==146797 and labels[303]=='costain983'
    assert len(groups['previous'])==137562 and len(groups['public'])==590
    assert len(groups['eligible'])==len(labels)-1-3*312
    assert len(groups['full'])==len(labels)-1
    assert all(303 not in g for g in groups.values())
    def fake(value):
        return dict(gain=value,omissions=[value],absolute={size:{'97.5':[value-.1,value+.1]} for size in (16384,65536)})
    rows = {site:{k:fake(0.) for k in m.REQUIRED} for site in m.prior.SITES}
    for index in (0,1):
        site = m.prior.SITES[index]
        rows[site] = {k:fake(.2) for k in m.REQUIRED}
        assert score.decision(rows)['qualifies']==bool(index)
    rows[m.prior.SITES[2]]['full'] = fake(-.5)
    assert not score.decision(rows)['qualifies']
