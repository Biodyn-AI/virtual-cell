"""Small synthetic reference masks, independent normal equations and field checks."""
import numpy as np
import pytest
import torch

from scripts import systems_protein_crossfit as m
from scripts import systems_protein_crossfit_score as score


def test_mask_is_real_and_simultaneous():
    torch.manual_seed(973)
    z = torch.randn(4,128,25)
    y = torch.randint(0,8,(4,128,6)).float()
    models = [m.twin.Twins().eval() for _ in range(3)]
    p = m.hidden(z,y,models)
    assert p.shape==(4,128,6)
    np.testing.assert_allclose(p.reshape(4,4,32,6).mean(2),.5,atol=2e-7)
    for k in range(4):
        new = y.clone()
        new[:,32*k:32*(k+1)] = 0.
        q = m.hidden(z,new,models)
        np.testing.assert_array_equal(q[:,32*k:32*(k+1)],p[:,32*k:32*(k+1)])
        assert np.max(abs(p-q))>1.e-6


def test_unbiased_midrank_ties_and_rotation():
    y = np.arange(128)[None,:,None]%3+np.zeros((2,128,6))
    p = np.full(y.shape,.5)
    e = m.errors(y,p)
    for k in range(128):
        peers = [j for j in range(128) if j!=k and j//32==k//32]
        delta = np.sign(y[:,k,None]-y[:,peers])
        np.testing.assert_allclose(e[:,k],delta.mean(1)/2,atol=1.e-15)
    np.testing.assert_array_equal(m.errors(y,p,True)[:,0],e[:,31])


@pytest.mark.parametrize('visible',[True,False])
def test_polynomial_and_ridge_are_equal_to_augmented_regression(visible):
    rng = np.random.default_rng(42)
    n = 4
    x,p = rng.normal(size=(n,128,5)),rng.random((n,128,6))
    residual = rng.normal(size=(n,128,6))
    b = m.basis(x,p,visible)
    assert b.shape==(n,128,20 if visible else 77)
    np.testing.assert_allclose(b.reshape(n,4,32,-1).mean(2),0.,atol=1.e-14)
    fits = m.regress(b,residual)
    for person in range(n):
        for kind,index,penalty in [(0,[person],32),(1,[i for i in range(n) if i!=person],36)]:
            d = b.shape[-1]
            design = np.vstack([np.vstack(b[index]),np.eye(d)*np.sqrt(penalty)])
            labels = np.vstack([np.vstack(residual[index]),np.zeros((d,6))])
            reference = np.linalg.lstsq(design,labels,rcond=None)[0]
            np.testing.assert_allclose(fits[kind,person],reference,atol=2.e-13)
    residual[0] += 5*rng.normal(size=(128,6))
    perturbed = m.regress(b,residual)
    np.testing.assert_allclose(perturbed[1,0],fits[1,0],atol=2e-13)
    np.testing.assert_array_equal(perturbed[0,1:],fits[0,1:])
    assert np.max(abs(perturbed[0,0]-fits[0,0]))>.01


def test_only_forecasts_are_scored_as_direct_terms():
    rng = np.random.default_rng(4)
    bank = rng.random((285,21,6))
    direct = rng.random((3,21,6))
    effects = rng.normal(size=(5,2,21,6))
    x = m.design(bank,direct,effects)
    assert x.shape==(328,21,6)
    np.testing.assert_allclose(x[288:].mean(1),0.,atol=1.e-14)
    np.testing.assert_array_equal(x[285:288],direct)
    y = rng.random((21,6))
    g = m.products(x,y)
    assert g.shape==(328,328)
    for j in [0,214,215,284,285,286,287,288,297,321,327]:
        e = x[j]-y if (j<215 or j in (285,286,287)) else x[j]
        np.testing.assert_allclose(g[j,j],np.mean(e**2))
    np.testing.assert_array_equal(x[:285],bank)


def test_control_terms():
    choices = {k:(ids[:n].tolist(),ids[n:].tolist()) for k,ids,n in m.selections()}
    assert list(choices)==list(m.MODES)
    assert choices['shift'][0][-1]==285 and choices['natural'][0][-1]==286
    assert choices['permuted'][0][-1]==287
    assert choices['no_direct'][0]==list(range(215))
    assert choices['no_residual'][1]==list(range(215,285))
    assert choices['no_peer'][1][-4:]==list(range(288,292))
    assert choices['no_self'][1][-4:]==list(range(292,296))
    assert choices['visible'][1][-8:]==list(range(320,328))
    assert choices['displaced'][1][-8:]==list(range(312,320))


def test_field_and_no_qualification_on_a_single_site():
    methods = [*m.prior.PUBLIC,*m.prior.CONVENTIONAL]
    methods += ['old'+str(k) for k in range(293-len(methods))]
    labels,_,groups = score.fields(methods+m.NAMES)
    assert len(labels)==137562 and labels[293]=='crossfit973'
    assert len(groups['previous'])==128627 and len(groups['public'])==590
    assert len(groups['eligible'])==len(labels)-1-3*302
    assert len(groups['full'])==len(labels)-1
    assert all(293 not in g for g in groups.values())
    def fake(value):
        return dict(gain=value,omissions=[value],absolute={size:{'97.5':[value-.1,value+.1]} for size in (16384,65536)})
    rows = {site:{k:fake(0.) for k in m.REQUIRED} for site in m.prior.SITES}
    for index in (0,1):
        site = m.prior.SITES[index]
        rows[site] = {k:fake(.2) for k in m.REQUIRED}
        assert score.decision(rows)['qualifies']==bool(index)
    rows[m.prior.SITES[2]]['full'] = fake(-.5)
    assert not score.decision(rows)['qualifies']
