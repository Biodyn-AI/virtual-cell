"""993 supplementary decomposition. Additivity by count and donor weighting."""
import numpy as np

from scripts import systems_citrate_convolution_positions as m


def test_hidden_denominator_is_every_eligible_compound_even_without_support():
    measured = np.array([[[.1,.2,0],[.1,0,.2]],[[.1,.1,0],[0,.3,0]]])
    mask = np.array([[True,True],[True,False]])
    pred = np.zeros((2,2,2,3))
    pred[:,:,0,0] = 1.
    pred[:,:,1,2] = 1.
    terms = m.hidden(measured,pred,mask)
    expected = []
    for targets,modes,ok in zip(measured,pred,mask,strict=True):
        losses = [.5*abs(q.sum()*a-q) for q,a in zip(targets[ok],modes[ok],strict=True)]
        expected.append(np.mean(losses,axis=0))
    np.testing.assert_allclose(terms,expected)
    np.testing.assert_allclose(terms[:,0,2],[.05,0.])
    np.testing.assert_allclose(terms[:,1,2],[.1,.1])


def test_donor_contributions_and_omissions_agree_with_fixed_comparison():
    d = np.array([0,1,1,2])
    values = np.array([[.4,-.05],[.3,.04],[.1,-.04],[.2,-.08]])
    pooled = np.stack([values[0],values[1:3].mean(0),values[3]])
    weights,freq = m.old.sampling.schedule(3)
    info = m.decompose(d,values,weights,freq)
    np.testing.assert_allclose(info['contributions'],pooled.mean(0))
    np.testing.assert_allclose(info['omissions'],(pooled.sum(0)-pooled)/2)
    assert set(info['intervals'])=={'16384','65536'}
    draws = weights[4:4+16384]@pooled
    expected = np.quantile(draws,[.0125,.9875],axis=0)
    for i,rec in enumerate(info['intervals']['16384']):
        np.testing.assert_allclose([rec['lower975'],rec['upper975']],expected[:,i])


def test_exact_support_bounds_use_ordered_sample_multiplicities():
    weights,freq = m.old.sampling.schedule(8)
    values = np.c_[np.ones(8),np.arange(8)==0]
    limits = m.decompose(np.arange(8),values,weights,freq)['intervals']['exact']
    np.testing.assert_equal(limits[0]['lower95'],1.)
    np.testing.assert_equal(limits[1]['lower95'],0.)
    np.testing.assert_equal(limits[1]['upper95'],3./8.)
