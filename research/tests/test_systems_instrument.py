"""Numerical identification, missing-data and held-program checks for study 616."""
import numpy as np
import pytest

from vhcell import systems_instrument as instrument


def test_response_monotone_with_analytical_slope_and_fit_recovery():
    z = np.linspace(-4.,4.,250)
    x = 2*np.sin(np.arange(len(z)))
    b,q = .17,.049
    values = instrument.intensity(z,b,q)
    assert np.all(np.diff(values)>0)
    numeric = (instrument.intensity(z+1e-5,b,q)-instrument.intensity(z-1e-5,b,q))/2e-5
    np.testing.assert_allclose(instrument.derivative(z,b,q),numeric,atol=2e-10)
    y = instrument.intensity(z+.5*x,b,q)-instrument.intensity(z-.5*x,b,q)
    params,report = instrument.fit_sensor(z,x,y,.04+z**2,.03+abs(x))
    np.testing.assert_allclose(params,[b,q],atol=1e-7)
    assert report['rank']==2 and not any(report['bounds'])


def test_reference_order_and_identity():
    genes = np.array([f'g{i}' for i in range(600)])
    u = np.linspace(-4.,4.,len(genes))
    x = np.sin(np.arange(len(genes)))
    a = instrument.intensity(u+x/2,.2,.1)-instrument.intensity(u-x/2,.2,.1)
    def packet(y):
        return dict(genes=genes.copy(),hgnc_id=np.arange(len(genes)),log2fc=y,
                    log2_mean=np.column_stack([u-y/2,u+y/2]),
                    technical_var=np.full_like(x,.015),stable_support=np.ones(len(genes),dtype=bool))
    sequence,array = packet(x),packet(a)
    array['stable_support'][50] = False
    array = {k:v[::-1] for k,v in array.items()}
    mapping,report = instrument.sensor(sequence,array,[genes[0],genes[50],'missing'])
    assert report['training']==599 and report['aligned']==1
    np.testing.assert_array_equal(mapping['z'][1:],[0.,0.])
    np.testing.assert_array_equal(instrument.transform(np.zeros((3,4)),mapping),np.zeros((3,4)))
    array['genes'][0] = 'QQQ'
    with pytest.raises(ValueError,match='identit'):
        instrument.sensor(sequence,array,genes)


def test_population_average_precedes_log_and_pulse_disappears():
    half = np.array([30.])
    times = np.array([0.,15.,30.,60.,90.,120.,150.])
    profiles = instrument.profiles(half,times)
    assert profiles.shape==(1,221,len(times)) and np.isfinite(profiles).all()
    np.testing.assert_array_equal(profiles[0,:,0],0.)
    np.testing.assert_array_equal(profiles[0,0],0.)
    immediate = np.array([0.,1-2**-.5,.5,.25,.125,.0625,.03125])
    shifted = np.r_[np.zeros(4),.5,.25,.125]
    expected = np.log2(1+(2**2-1)*(immediate+shifted)/2)
    assert np.any(np.max(abs(profiles[0]-expected),axis=1)<1e-12)
    logs = instrument.profiles(half,times,'instrument_log')
    assert np.max(logs-profiles)<1e-12 and np.min(logs-profiles)<-.01
    assert instrument.profiles(half,times,'instrument_single').shape[1]==111


@pytest.mark.parametrize('normal',[True,False])
def test_correlated_assay_restrictions_before_inversion(normal):
    rng = np.random.default_rng(42)
    obs = rng.normal(size=(6,4))
    obs[0] = np.nan
    obs[1::2,1] = np.nan
    curves = rng.normal(size=(6,5,4))
    matrix = rng.normal(size=(6,4,4))
    covariance = matrix@matrix.transpose(0,2,1)+np.eye(4)*.1
    score = instrument.likelihood(curves,obs,covariance,normal)
    for i,vector in enumerate(obs):
        keep = np.isfinite(vector)
        restricted = covariance[i][np.ix_(keep,keep)]
        for j,forecast in enumerate(curves[i]):
            delta = vector[keep]-forecast[keep]
            dist = delta@np.linalg.solve(restricted,delta) if keep.any() else 0.
            expected = -.5*dist if normal else -.5*(5+sum(keep))*np.log1p(dist/5)
            np.testing.assert_allclose(score[i,j],expected,atol=2e-13)


def test_weights_match_literal_em_and_exclude_application_rows():
    rng = np.random.default_rng(55)
    scores = rng.normal(size=(26,6))
    fit = np.arange(len(scores))%2==0
    freq = instrument.frequencies(scores[fit])
    membership = np.exp(scores[fit])
    p = np.ones(6)/6
    for _ in range(40):
        update = p[None,:]*membership
        p = (1+(update/update.sum(axis=1,keepdims=True)).sum(axis=0))/(fit.sum()+6)
    np.testing.assert_allclose(freq,p,atol=1e-14)
    valid = np.ones(len(scores),dtype=bool)
    valid[0] = False
    fold = instrument.groups(len(scores))
    focal,other = np.flatnonzero(fold==1)[-2:]
    first = instrument.membership(scores,valid)
    scores[[other,0]] *= -100.
    second = instrument.membership(scores,valid)
    np.testing.assert_allclose(first[focal],second[focal],atol=1e-14)
    np.testing.assert_allclose(first.sum(axis=1),1.)


def test_lower_quantile_and_order_invariance():
    curves = np.array([[[1.,5.],[-1.,8.],[2.,-3.]]])
    weights = np.array([[.25,.25,.5]])
    expected = np.array([[1.,-3.]])
    np.testing.assert_array_equal(instrument.median(curves,weights),expected)
    np.testing.assert_array_equal(instrument.median(curves[:,::-1],weights[:,::-1]),expected)


def _mapping(n):
    z = np.linspace(-2.,2.,n)
    return dict(z=z,shuffled=z[::-1],parameters=(.1,.2),ordinary=(.2,.15),local=np.ones(n)*.7)


@pytest.mark.parametrize('rna_source',[True,False])
def test_full_field_finite_and_no_destination_measurements(rna_source):
    n = 20
    genes = np.array([str(i) for i in range(n)])
    half = np.linspace(20,300,n)
    rng = np.random.default_rng(127)
    y = rng.normal(0,.35,(n,3))
    y[0] = np.nan
    y[1,2] = np.nan
    sample = (genes,np.array([15.,60.,180.]),y)
    maps = {'RNA':None,'A':_mapping(n),'B':_mapping(n)}
    training = {'RNA':sample} if rna_source else {'A':sample,'B':sample}
    query = {key:np.array([0.,20.,60.,120.,180.,240.]) for key in maps if key not in training}
    tech = np.full((n,4),.03) if rna_source else None
    predictions = instrument.forecasts(training,query,genes,half,maps,tech)
    assert len(instrument.NAMES)==15
    for target, estimates in predictions.items():
        assert tuple(estimates)==instrument.NAMES
        for array in estimates.values():
            assert array.shape==(n,6) and np.isfinite(array).all()
            np.testing.assert_allclose(array[0],0.,atol=1e-14)
            np.testing.assert_allclose(array[:,0],0.,atol=1e-14)
            np.testing.assert_allclose(array[:,-1],array[:,-2],atol=1e-14)
        if not rna_source:
            np.testing.assert_array_equal(estimates['instrument_no_counts'],estimates['instrument'])
    with pytest.raises(ValueError):
        instrument.forecasts(training,query,genes[::-1],half,maps,tech)
    with pytest.raises(ValueError):
        instrument.forecasts(training,{'RNA':query[next(iter(query))],'A':query[next(iter(query))]},
                             genes,half,maps,tech)
