"""Synthetic cross-program transfer checks, including rank-deficient anchors."""
import numpy as np
from scripts import trajectory1061_issue as fit
from scripts import trajectory1061_verify as audit


def test_strict_program_exclusions():
    assert fit.sources('Kiselev')==['GSE33538','GSE53405','GSE14987']
    assert fit.sources('Weizmann')==['GSE69822','GSE14987']
    for lab in fit.RECEIVERS:
        assert not set(fit.sources(lab))&set(fit.RECEIVERS[lab])


def test_only_cross_study_products_identify_shared_factors():
    t = np.array([10.,75.,90.,120.,20.,90.,120.])
    g = np.array([0,0,0,0,1,1,1])
    design = fit.basis(t)
    true = np.array([.15,.3,.2,.08])
    signal = (design*true)@design.T
    weights = np.full(signal.shape,120)
    a = fit.factors(signal,weights,t,g,False)
    shifted = signal+4.*np.equal.outer(g,g)
    b = fit.factors(shifted,weights,t,g,False)
    np.testing.assert_array_equal(a,b)
    assert np.linalg.norm(a-true)<.08
    assert np.linalg.eigvalsh(fit.noise(shifted,t,g,a)).min()>0.
    assert not fit.factors(signal*0,weights,t,g,False).any()


def test_independent_decoder_missing_genes_noise_and_median():
    rng = np.random.default_rng(42)
    t = np.array([20,60,120,40,80,120])
    g = np.repeat([0,1],3)
    q = np.array([15,40,120])
    y = rng.normal(size=(90,6))
    y[:,3:] += y[:,:3]
    y[0] = np.nan
    y[2:6,:3] = np.nan
    y[8,1] = 900.
    pred,params = fit.decode(y,t,g,q)
    assert pred.shape==(4,90,3)
    np.testing.assert_allclose(pred[:,0],0.,atol=1.e-7)
    assert np.linalg.norm(pred[0]-pred[1])>1.e-3
    assert np.isfinite(pred).all()
    audit.condition(y,t,g,q,params,pred)
    reflected,_ = fit.decode(-y,t,g,q)
    np.testing.assert_allclose(reflected,-pred,atol=1.e-7)


def test_self_control_and_diagonal_noise_with_one_wolfer_time():
    rng = np.random.default_rng(77)
    t = np.array([15,40,90,180,300,120])
    g = np.array([0,0,0,0,0,1])
    q = np.array([20,60,120])
    y = rng.normal(size=(130,6))+rng.normal(size=(130,1))
    for within,diagonal in [(True,False),(False,True)]:
        pred,moments = fit.decode(y,t,g,q,within,diagonal,False)
        audit.condition(y,t,g,q,moments,pred,within,diagonal)
        if diagonal:
            np.testing.assert_array_equal(moments[1],np.diag(np.diag(moments[1])))


def test_all_1053_methods_retained_once():
    names,parts,groups = audit.score.roster(['zero','1022.coupled','toy'])
    assert len(parts)==248 and len(groups['local'])==247
    assert len(groups['transfer'])==248
    assert names[248:496]==audit.before.controls()[0]
    assert len(names)==len(set(names)) and names[0]=='1061.shared'
    assert names.index('1022.coupled') in groups['pre1053']
