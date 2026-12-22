import numpy as np
import pytest

from scripts.systems_observer_issue import instrument_maps, all_forecasts, NAMES


def reference_bank(n=160):
    genes = np.array([f'G{i}' for i in range(n)])
    x = np.tile([-.75,.75,-1.5,1.5],n//4)
    def sample(k):
        return dict(genes=genes,log2fc=x*k,technical_var=np.zeros(n),log2_mean=np.ones((n,2)))
    return genes,{'RNAseq':sample(1.),'GPL6244':sample(.55),'GPL5188_MU':sample(.5)}


def test_instrument_maps_exclude_ambiguous_vt_block():
    genes,samples = reference_bank()
    maps,report = instrument_maps(samples,genes)
    assert len(report)==2
    np.testing.assert_allclose(maps['GSE53405']['local'],.5)
    np.testing.assert_allclose(maps['GSE33538']['global'],.55)
    np.testing.assert_allclose(maps['GSE69822']['strata'],1.)
    with pytest.raises(ValueError):
        instrument_maps({**samples,'GPL5188_VT':samples['RNAseq']},genes)


def test_same_genes_different_receiving_platforms():
    genes,samples = reference_bank()
    maps,_ = instrument_maps(samples,genes)
    rng = np.random.default_rng(16)
    y = rng.normal(size=(len(genes),3))*.22
    t = np.array([15.,60.,90.])
    training = {'GSE69822':(genes,t,y)}
    curves = all_forecasts(training,{'GSE53405':t,'GSE33538':t},genes,np.full(len(genes),240.),
                           maps,None,np.ones_like(y))
    assert tuple(curves['GSE53405'])==NAMES
    checks = curves['GSE53405']
    np.testing.assert_allclose(checks['observer'],curves['GSE33538']['observer']*(.5/.55))
    np.testing.assert_allclose(checks['sensor_linear'],.5*(y-np.median(y,axis=0)))
    np.testing.assert_array_equal(checks['sensor_identity'],curves['GSE33538']['sensor_identity'])
    assert all(v.shape==y.shape and np.isfinite(v).all() for v in checks.values())


def test_calibrated_recovery_from_two_array_platforms():
    genes,samples = reference_bank()
    maps,_ = instrument_maps(samples,genes)
    rng = np.random.default_rng(40)
    y = rng.normal(size=(len(genes),3))*.2
    t = np.array([20.,50.,90.])
    training = {'GSE33538':(genes,t,.55*y),'GSE53405':(genes,t,.5*y)}
    curves = all_forecasts(training,{'GSE69822':t},genes,np.full(len(genes),240.),maps,None,
                           np.ones((len(genes),2*len(t))))['GSE69822']
    np.testing.assert_allclose(curves['sensor_linear'],y-np.median(y,axis=0),atol=1.e-12)
    assert 'sensor_no_counts' not in NAMES or np.array_equal(curves['sensor_no_counts'],curves['observer'])
