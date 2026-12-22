import numpy as np
import pytest

from vhcell import systems_fusion as f
from vhcell.systems_triangulation import Source


def test_leaf_contributions_are_equal_by_tree_and_calibrated_within_leaf():
    tree = np.array([[0,1],[0,2],[0,2],[1,2]])
    bins = np.array([4,8,4,0])
    x = f.leaf_distribution(tree,np.array([[0,1],[1,2]]),bins,9)
    expected = np.zeros_like(x)
    expected[0,[4,8]] = [5/6,1/6]
    expected[1,[0,4,8]] = [2/3,1/6,1/6]
    np.testing.assert_allclose(x,expected)
    with pytest.raises(ValueError):
        f.leaf_distribution(tree,np.array([[2,1]]),bins,9)


def test_product_cancels_the_repeated_prior_and_preserves_a_common_forecast():
    a,b,c = np.random.default_rng(42).dirichlet(np.ones(121),size=(3,9))
    np.testing.assert_allclose(f.combine(a,b,b,1.),a)
    np.testing.assert_allclose(f.combine(c,c,c,.85),c)
    d = f.combine(a,b,c,.85)
    np.testing.assert_allclose(d.sum(1),1.)
    np.testing.assert_allclose(d,f.combine(b,a,c,.85))
    np.testing.assert_allclose(f.combine(a,b,c,.5),np.sqrt(a*b)/np.sqrt(a*b).sum(1,keepdims=True))


def test_quantiles_are_symmetric_and_interpolate_across_bins():
    p = np.zeros((2,121))
    p[0,60] = 1.
    p[1,61:63] = [.25,.75]
    np.testing.assert_allclose(f.median(p),[0.,.15*np.sinh((1.5+1./3)/12)],atol=1.e-14)
    np.testing.assert_allclose(f.median(p[:,::-1]),-f.median(p),atol=1.e-14)
    a = f.smooth(p)
    np.testing.assert_allclose(a.sum(1),1.)
    assert a.min()>=.01/121 and a[1,62]>a[1,61]


def test_label_mask_one_missing_series_and_interpolation_from_zero():
    def block(y):
        return Source(np.array([20.,40.]),np.array(y),np.zeros((3,2,2)),np.full(3,.5))
    a = block([[.5,1.],[np.nan]*2,[np.nan]*2])
    b = block([[-.5,np.nan],[0.,1.],[np.nan]*2])
    value = f.label([a,b],np.array([10,30,60]))
    np.testing.assert_allclose(value,[[0.,.25,.5],[0.,1.,2.],[np.nan]*3],equal_nan=True)


def test_simulation_weights_exclude_application_genes_from_type_learning():
    history = np.array([[0,0,0],[10,1,1],[130,.4,.7]])
    query = np.array([10.,30.])
    n = 8
    fit = np.arange(n)<4
    a = Source(np.array([20,60]),np.zeros((n,2)),np.tile(np.eye(2)*.02,(n,1,1)),np.ones(n))
    bank,indices,axis = f.simulator(history,np.r_[query,a.times],np.ones(n)*12,np.ones(n)*240)
    first = f.simulated([a],fit,query,bank,indices,axis)
    a.y[~fit] = 2.
    second = f.simulated([a],fit,query,bank,indices,axis)
    np.testing.assert_array_equal(first[fit],second[fit])
    np.testing.assert_allclose(first[:,:,:4].sum(-1),1.)
    assert np.max(abs(second-first))>.01


def test_label_changes_on_application_genes_cannot_affect_direction():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(130,3,7))
    y = rng.normal(size=(130,3))
    fit = np.arange(len(y))%2==0
    y[:2,1] = np.nan
    one = f.direction(x,y,fit)
    y[~fit] *= -13.
    two = f.direction(x,y,fit)
    np.testing.assert_array_equal(one,two)
    assert one.shape==(65,3,121)
    np.testing.assert_allclose(one.sum(-1),1.)


def test_annotated_clocks_keep_missingness_distinct_from_no_peak():
    genes = np.array(['AA','BB','CC','DD'])
    chrom = dict(genes=genes,channels=f.CHANNELS,available=np.ones((4,7),bool),
                 overlap_bp=np.zeros((4,7)),upstream_bp=np.full((4,7),2001.))
    chrom['overlap_bp'][0,1] = np.nan
    chrom['available'][0,1] = False
    clocks = dict(genes=genes,rna_half_min=np.array([60.,np.nan,120.,np.nan]),
                  rna_shuffle_min=np.array([120.,np.nan,60.,np.nan]))
    panel = genes[[2,0,1]]
    native = np.full(3,240.)
    ready = f.annotations(chrom,clocks,panel,native)
    lifetime,marks = ready['response']
    np.testing.assert_array_equal(lifetime,[120.,60.,240.])
    np.testing.assert_array_equal(ready['shuffle_stability'][0],[60.,120.,240.])
    np.testing.assert_array_equal(ready['no_stability'][0],native)
    np.testing.assert_array_equal(marks[:,1],[0.,-1.,0.])
    np.testing.assert_array_equal(ready['upstream'][1][:,1],[1.,-1.,1.])
    np.testing.assert_array_equal(ready['shuffle_chromatin'][1]<0,marks<0)
    with pytest.raises(ValueError):
        f.annotations(chrom,dict(clocks,genes=genes[::-1]),panel,native)
    with pytest.raises(ValueError):
        f.annotations(chrom,clocks,['EE'],[60.])


def test_full_transfer_keeps_both_directions_and_every_ablation():
    n = 80
    genes = np.arange(n).astype(str)
    rng = np.random.default_rng(16)
    training = {key:(genes,np.array([20,50,100]),rng.normal(size=(n,3))*.22)
                for key in ('GSE33538','GSE53405','E-MTAB-9881')}
    gains = {key:np.ones(n) for key in training}
    history = np.array([[0,0,0],[10,1,1],[130,.4,.7]])
    clocks = np.full(n,240.)
    marks = np.ones((n,7))
    contexts = {k:(clocks,marks) for k in ('response','basic','no_anchor','no_pulse',
        'shuffle_chromatin','no_chromatin','no_stability','shuffle_stability','upstream')}
    out = f.forecast(training,gains,rng.normal(size=n),np.array([25,60]),history,
                     np.full(n,16.),clocks,None,contexts)
    assert len(out)==16
    assert all(v.shape==(n,2) and np.isfinite(v).all() for v in out.values())
    np.testing.assert_array_equal(out['fusion_response'],out['fusion_no_stability'])
    assert (out['fusion_first']!=out['fusion_second']).any()
