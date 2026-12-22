import numpy as np
import pytest

from vhcell.systems_observer import calibrate, empirical_shape, sensor_prediction, kinetic_shape


def reference(n=400):
    x = np.tile([-.75,.75,-1.5,1.5],n//4)
    genes = np.array([f'G{i}' for i in range(len(x))])
    abundance = np.arange(len(x))/100
    def sample(response,variance=0.):
        return dict(genes=genes,log2fc=response.copy(),technical_var=np.full(len(x),variance),
                    log2_mean=abundance[:,None]+response[:,None]*[-.5,.5])
    return genes,x,sample


def test_recover_known_slope_and_fallback_for_unmapped_gene():
    genes,x,sample = reference()
    maps,info = calibrate(sample(x),sample(.53*x),[*genes,'unmapped'])
    for k in ('global','strata','local'):
        np.testing.assert_allclose(maps[k],.53,atol=1.e-12)
    assert info['training']==len(x)
    assert info['matched']==len(x)
    assert len(info['bins'])==8


def test_technical_noise_subtracted_and_mapping_robust_to_order():
    genes,x,sample = reference()
    cov = np.tile([.02,.04,.05,.01],len(x)//4)
    r = sample(x)
    r['technical_var'] = cov
    a = sample(.65*x,.03)
    perm = np.random.default_rng(411).permutation(len(genes))
    maps,_ = calibrate(r,{k:v[perm] for k,v in a.items()},genes)
    w = 1/(.25**2+cov+.03)
    expected = sum(w*.65*x*x)/sum(w*(x**2-cov))
    np.testing.assert_allclose(maps['global'],expected)
    direct,_ = calibrate(r,a,genes)
    np.testing.assert_allclose(maps['local'],direct['local'])


def test_gain_stratification_local_correction_and_ineligible_measurement():
    genes,x,sample = reference()
    y = x*np.repeat([.3,1.],len(x)//2)
    a = sample(y)
    # Preserve a centered reference median when dropping unmatched data.
    a['log2fc'][[0,5]] = np.nan
    a['technical_var'][1] = .3
    maps,info = calibrate(sample(x),a,genes)
    assert maps['local'][2] < maps['strata'][2] < maps['global'][2]
    assert maps['local'][1]==maps['strata'][1]
    assert maps['local'][0]==maps['global'][0]
    assert info['training']==len(x)-3
    with pytest.raises(ValueError):
        calibrate(sample(x),sample(x*0),['A','A'])
    with pytest.raises(ValueError):
        calibrate(sample(x),sample(x,10.),genes)


def test_empirical_shape_matches_independent_clipped_second_moment():
    rng = np.random.default_rng(6)
    y = rng.normal(size=(125,3))
    noise = np.tile(np.eye(3)*.03,(125,1,1))
    noise[0,0,0] = .35
    y[1,2] = np.nan
    observed = empirical_shape(y,noise)
    usable = y[2:]
    limit = np.maximum(.1,4*np.median(abs(usable-np.median(usable,0)),0)/.67449)
    expected = sum(np.outer(z,z) for z in np.clip(usable,-limit,limit))/len(usable)-.03*np.eye(3)
    np.testing.assert_allclose(observed, expected/np.diag(expected).mean())
    assert empirical_shape(np.zeros_like(y),noise) is None
    with pytest.raises(ValueError):
        empirical_shape(y[:10],noise[:10])


def test_empirical_negative_directions_removed_and_kinetic_clock_shape():
    y = np.tile(np.linspace(-.9,.9,64)[:,None],(1,3))
    noise = np.tile(.02*np.eye(3),(64,1,1))
    np.testing.assert_allclose(empirical_shape(y,noise),np.ones((3,3)),atol=1.e-13)
    k = kinetic_shape(np.array([40.,240.]),np.array([10.,30.,60.,90.]))
    assert k.shape==(2,4,4) and np.linalg.eigvalsh(k).min()>-1.e-12
    np.testing.assert_allclose(np.trace(k,axis1=1,axis2=2),4.)
    assert not np.allclose(k[0],k[1])


def test_held_instrument_changes_only_the_output_scale():
    rng = np.random.default_rng(25)
    y = rng.normal(size=(100,4))*.35
    y[0] = np.nan
    times = np.array([15.,45.,90.,180.])
    clocks = np.array([0.,15.,40.,200.,300.])
    half = np.full(100,140.)
    source = [(np.arange(100),times,y)]
    errors = [np.tile(.02*np.eye(4),(100,1,1))]
    inputs = [np.full(100,.65)]
    a = sensor_prediction(source,errors,half,clocks,inputs,np.full(100,.51))
    b = sensor_prediction(source,errors,half,clocks,inputs,np.ones(100))
    np.testing.assert_allclose(a,.51*b)
    assert (a[0]==0.).all() and (a[:,0]==0.).all()
    np.testing.assert_array_equal(a[:,-1],a[:,-2])
    assert np.abs(a).max()>0.
    with pytest.raises(ValueError):
        sensor_prediction(source,errors,half,clocks,[np.zeros(100)],np.ones(100))
