import numpy as np
from scipy.special import expit, logit
from scripts import systems_division_direction as d


def example():
    return np.random.default_rng(42).normal(size=(11,4,2)),np.linspace(.01,.5,11)


def test_playing_backwards_negates_velocity_and_reverses_time():
    seq,p = example()
    rev = d.reverse(seq)
    np.testing.assert_array_equal(rev[:,0],-seq[:,-1])
    np.testing.assert_array_equal(d.reverse(rev),seq)
    x = d.features(seq,p,'joint')
    y = d.features(rev,p,'joint')
    a,b = x[:,:96],x[:,96:192]
    np.testing.assert_allclose(y[:,:96],-a)
    np.testing.assert_allclose(y[:,96:192],b)
    np.testing.assert_allclose(a+b,d.map_steps(seq),atol=1.e-15)
    np.testing.assert_allclose(x[:,192:],x[:,:192]*((p-.1)/(p+.1))[:,None])


def test_nulls_and_collapsed_path_preserve_the_specified_information():
    seq,p = example()
    even,odd = [d.features(seq,p,key) for key in ('even','odd')]
    assert even.shape==odd.shape==(11,192)
    np.testing.assert_allclose(even,d.features(d.reverse(seq),p,'even'))
    np.testing.assert_allclose(odd,-d.features(d.reverse(seq),p,'odd'))
    np.testing.assert_allclose(d.features(seq,p,'net'),d.features(seq[:,::-1],p,'net'),atol=1.e-14)
    for k,j in [('area',1),('shape',0)]:
        other = seq.copy()
        other[:,:,j] += 5.
        np.testing.assert_equal(d.features(seq,p,k),d.features(other,p,k))
    np.testing.assert_equal(d.features(seq,p,'plain'),d.features(seq,p,'joint')[:,:192])


def test_direct_newton_step_matches_sequential_updates():
    seq,p = example()
    x = seq.reshape(len(p),-1)
    y = np.arange(len(p))%2
    stats = d.accumulate(None,x[:6],p[:6],y[:6],2.)
    stats = d.accumulate(stats,x[6:],p[6:],y[6:],.5)
    lhs,rhs = 8*np.eye(x.shape[1]),np.zeros(x.shape[1])
    for i,row in enumerate(x):
        weight = 2 if i<6 else .5
        lhs += weight*p[i]*(1-p[i])*np.outer(row,row)
        rhs += weight*row*(y[i]-p[i])
    np.testing.assert_allclose(lhs@d.solve(stats),rhs)


def test_nominee_control_order_clipping_and_assignment():
    _,p = example()
    field = np.arange(len(p))//4
    ids = dict(field=field,hour=np.full(len(p),48))
    changes = {name:np.linspace(-2,3,len(p)) for name in (*d.FITS,'reverse')}
    estimates = d.forecasts(p,ids,changes)
    joint = expit(logit(p)+.5*changes['joint'].clip(-1.5,1.5))
    np.testing.assert_allclose(estimates[:,-1],joint)
    assert d.NAMES[-1]=='direction_joint' and estimates.shape==(11,11)
    for group in np.unique(field):
        i = field==group
        np.testing.assert_allclose(estimates[i,-2],(p[i]+np.roll(joint[i]-p[i],1)).clip(0,1))


def test_last_pilot_slice_never_reaches_the_query_block():
    for n in (1085,4096,177493):
        stacked = np.arange(n+1600)
        np.testing.assert_array_equal(np.concatenate([stacked[ix] for ix in d.batches(n)]),np.arange(n))
