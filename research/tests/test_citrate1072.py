"""Synthetic checks of 1072 reference calibration and constrained median."""
import numpy as np
import pytest
from scipy.optimize import linprog
from scripts import citrate1072 as model
from test_citrate1056 import panels


def test_mass_constrained_median_matches_absolute_loss_linear_program():
    rng=np.random.default_rng(42)
    for count in (2,6):
        x=rng.dirichlet(np.ones(6),count)
        w=rng.dirichlet(np.ones(count))
        a=np.tile(np.eye(6),(count,1))
        identity=np.eye(x.size)
        trial=linprog(np.r_[np.zeros(6),np.repeat(w,6)],
                      np.block([[a,-identity],[-a,-identity]]),np.r_[x.ravel(),-x.ravel()],
                      np.r_[np.ones(6),np.zeros(x.size)][None,:],[1.],
                      options={'threads':1})
        assert trial.success
        z=model.median(x,w)
        assert np.min(z)>=0 and abs(z.sum()-1)<1.e-12
        np.testing.assert_allclose(w@np.abs(z-x).sum(1),trial.fun,atol=1.e-12)
        np.testing.assert_allclose(model.median(x[::-1],w[::-1]),z,atol=1.e-12)


def test_tied_slopes_split_mass_proportionally():
    x=np.array([[.2,.7,.1],[.4,.1,.5]])
    np.testing.assert_allclose(model.median(x,np.array([.5,.5])),x.mean(0))
    np.testing.assert_allclose(model.median(x,np.array([.8,.2])),x[0])
    np.testing.assert_allclose(model.median(x[:1],np.ones(1)),x[0])


def test_exclusion_and_normal_calibration():
    p,y=panels()
    source={'Michigan':y['Michigan']}
    with pytest.raises(ValueError):
        model.transfer(p,dict(source,Texas=y['Texas']),'Texas')
    out,stats=model.transfer(p,source,'Texas')
    assert set(out)==set(model.CONTROLS)|{'calibrate1072'}
    assert np.all((stats['factor']>=0)&(stats['factor']<=1))
    for value in out.values():
        np.testing.assert_allclose(value.sum(1),p['Texas']['m'],atol=1.e-12)
        assert value.min()>=0
    p['Texas']['known'][1:]=p['Texas']['known'][1:,::-1]
    changed,stat=model.transfer(p,source,'Texas')
    for key in out:
        np.testing.assert_allclose(changed[key][0],out[key][0],atol=1.e-13)
    for k in ('prior_t','prior_r','factor'):
        np.testing.assert_equal(stats[k],stat[k])
    np.testing.assert_equal(out['no_reference1072'],changed['no_reference1072'])


def test_equal_profiles_recover_the_normal():
    p,y=panels()
    query=p['Michigan']
    query['t']=query['r'].copy()
    query['contrast'].fill(0.)
    out,stats=model.transfer(p,{s:y[s] for s in ('Texas','Kidney')},'Michigan')
    np.testing.assert_allclose(stats['factor'],1.,atol=1.e-12)
    np.testing.assert_allclose(out['calibrate1072'],query['m'][:,None]*query['known'],atol=1.e-12)


def test_primary_and_expanded_fields():
    from scripts.citrate1072_score import assess
    p,y=panels()
    rng=np.random.default_rng(42)
    q=p['Texas']
    estimates={k:rng.dirichlet(np.ones(6),len(q['d']))*q['m'][:,None] for k in model.NAMES}
    points,checks,drops=assess('Texas',q['d'],y['Texas'],estimates)
    fields={r['comparison']:r['competitors'] for r in checks}
    assert len(points)==1926 and len(checks)==252 and len(drops)==168
    assert fields['field']==1820 and fields['expanded']==1925
    assert fields['previous']==1080 and fields['original1056']==477 and fields['controls']==92
