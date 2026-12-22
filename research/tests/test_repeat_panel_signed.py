import numpy as np
import pytest

from scripts.repeat_panel_signed import coefficients, fit, select, update, METHODS
from scripts.repeat_surface_score import WIDTHS


def test_identify_changes_and_nonnegative_control():
    rng = np.random.default_rng(98)
    obs = rng.normal(size=(100,3))
    trial = np.array([-.45,.65,1.35])
    anchor = -obs@trial
    residual = np.column_stack([obs+anchor[:,None],anchor])
    gram = residual.T@residual/len(residual)
    w = coefficients(gram,3)
    direct = np.linalg.lstsq(np.vstack([obs,np.diag(np.sqrt(.025*(obs**2).sum(0)))]),
                             np.r_[-anchor,np.zeros(3)],rcond=None)[0]
    np.testing.assert_allclose(w[:3],direct,rtol=0.,atol=2.e-13)
    assert w.sum()==pytest.approx(1.) and w.min()<0.
    c = coefficients(gram,3,nonnegative=True)
    assert c.min()>=-1.e-12 and c.sum()==pytest.approx(1.)
    a = obs@c[:3]+anchor
    grad = np.r_[obs.T@a+.025*(obs**2).sum(0)*c[:3],0.]
    assert c@grad-grad.min()<1.e-5


def test_held_site_and_response_free_column_selection():
    rng = np.random.default_rng(6)
    labels = ['population','pit_raw','forest_penalized']+[f'v{j}' for j in range(41)]+[
        'panel_forest','matched_proxy387','matched_no_reference387','matched_no_state387',
        'matched_no_visible387','matched_unshrunk387','matched387']
    names = ['left','population','calibrated',*labels[1:]]
    assert [names[i] for i in select(names)]==labels
    with pytest.raises(ValueError):
        select(names+['population'])
    x = rng.normal(size=(4,7,72,51))
    grams = dict(zip('ABCD',x.swapaxes(-1,-2)@x/72,strict=True))
    forecast = fit(grams,labels,'B')
    grams['B'][:] = np.nan
    repeat = fit(grams,labels,'B')
    assert forecast.shape==(7,len(METHODS),51)
    np.testing.assert_array_equal(forecast,repeat)
    np.testing.assert_allclose(forecast.sum(2),1.,rtol=0.,atol=1.e-12)
    np.testing.assert_array_equal(forecast[:,METHODS.index('signed_earlier'),-6:],0.)
    assert forecast[:,METHODS.index('signed_convex')].min()>=-1.e-12


def test_projection_and_per_cell_inequality():
    rng = np.random.default_rng(12)
    inputs = np.sort(rng.random((5,11,64)),axis=-1)
    weights = rng.normal(size=(8,5))
    weights[:,0] += 1.-weights.sum(1)
    revised,raw = update(weights,inputs)
    np.testing.assert_allclose(raw,np.einsum('kv,vct->kct',weights,inputs))
    assert np.min(np.diff(revised,axis=-1))>=0 and revised.min()>=0 and revised.max()<=1
    truth = np.arange(64)[None,:]>=rng.integers(0,65,(11,1))
    assert np.all((revised-truth)**2@WIDTHS<=((raw-truth)**2@WIDTHS)+1.e-13)
    original,_ = update(np.eye(5),inputs)
    np.testing.assert_allclose(original,inputs,rtol=0.,atol=1.e-14)
