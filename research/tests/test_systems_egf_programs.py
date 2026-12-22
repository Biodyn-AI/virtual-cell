import numpy as np
import pytest
import torch

from vhcell import systems_egf_programs as programs
from vhcell.systems_cis_dynamics import Inputs


def toy():
    rng = np.random.default_rng(42)
    n = 64
    def block(k):
        return rng.random((n,k))
    train = np.arange(n)<48
    y = rng.normal(size=(n,17))
    y[~train] = np.nan
    y[5,3] = np.nan
    series = np.repeat(np.arange(6),[5,3,5,2,1,1])
    inputs = Inputs(block(7),block(9),block(9),block(9),np.full(n,10.),np.full(n,240.),
                    series,np.arange(17)*20.)
    profiles = block(12),block(5)
    line = block(28)
    line[:2] = np.nan
    return inputs,profiles,line,y,train


def test_component_geometry_matches_svd_and_is_inductive():
    _,_,line,_,train = toy()
    x = np.nan_to_num(line)
    x -= x[train].mean(0)
    z = programs.components(x,train,6)
    u,d,_ = np.linalg.svd(x[train],full_matrices=False)
    expected = u[:,:6]*d[:6]
    np.testing.assert_allclose(z[train]@z[train].T,expected@expected.T,atol=2e-6)
    x[~train] += 1000
    np.testing.assert_allclose(z[train],programs.components(x,train,6)[train])


def test_no_held_normalization_or_available_responses():
    inputs,profiles,line,y,train = toy()
    a = programs.views(inputs,profiles,line,train)
    line[-1] += 55.
    b = programs.views(inputs,profiles,line,train)
    for left,right in zip(a,b,strict=True):
        assert np.isfinite(left).all()
        np.testing.assert_allclose(left[:-1],right[:-1])
    y[-1,0] = 0.
    with pytest.raises(ValueError):
        programs.fit(inputs,profiles,line,y,train)
    line[3,4] = -1.
    with pytest.raises(ValueError):
        programs.views(inputs,profiles,line,train)


def test_laplacian_respects_distance_and_uses_only_training_anchors():
    x = np.array([[1.,0.],[0.,1.],[1.,0.],[-1.,0.]])
    train = np.array([True,True,False,False])
    z = programs.landmarks([x],train,2)
    np.testing.assert_allclose(z[0],z[2])
    assert z[2].max()==1. and (z[3]<z[2].max()).all() and (z>0).all()
    assert z.shape==(4,2)


def test_no_line_and_no_dynamics_disable_only_their_own_branch():
    torch.manual_seed(15)
    network = programs.Regulation([4]*4,17).eval()
    x = [torch.randn(7,4) for _ in range(4)]
    k = torch.rand(7,17,4)*.1
    ids = torch.arange(17)%6
    scale = torch.ones(17)
    def pred(mode):
        return network(x,k,ids,scale,mode)[0].detach()
    before = {m:pred(m) for m in programs.MODES}
    x[-1] += 12.
    torch.testing.assert_close(pred('no_lines'),before['no_lines'])
    assert not torch.equal(pred('regulated'),before['regulated'])
    x[-1] -= 12.
    k.zero_()
    torch.testing.assert_close(pred('direct'),before['direct'])
    assert not torch.equal(pred('regulated'),before['regulated'])


def test_deterministic_multi_clock_forecasts_and_missing_values():
    torch.set_num_threads(1)
    args = toy()
    a = programs.fit(*args,seeds=[1],epochs=2,trees=2)
    b = programs.fit(*args,seeds=[1],epochs=2,trees=2)
    assert tuple(a)==programs.NEW
    for name,p in a.items():
        assert p.shape==(16,17) and np.isfinite(p).all()
        np.testing.assert_equal(p,b[name])


def test_conditional_stack_learns_amplitude_reversal_by_strength():
    x = np.tile(np.array([-.08,.08,-.9,.9]),100).reshape(-1,1)
    y = np.where(abs(x)>.5,1.35*x,.6*x)
    bank = np.stack([x,.9*x,np.zeros_like(x)])
    y[0,0] = np.nan
    out,notes = programs.pool(bank,bank[:,:4],y)
    assert np.abs(out-y[4:8]).mean()<.035
    assert notes['success']
    bank[0,0,0] = np.inf
    with pytest.raises(ValueError):
        programs.pool(bank,bank[:,:4],y)


def test_crossfit_predicts_only_inner_assignment_and_rejects_bad_ids():
    fold = np.repeat(np.arange(4),3)
    parts = []
    for k in (1,2,3):
        ids = np.flatnonzero((fold==0)|(fold==k))
        p = np.full((len(programs.BASE),len(ids),17),k,dtype=float)
        p[:,fold[ids]==0] = -99.
        parts.append(('0'+str(k),ids,p))
    out = programs.crossfit(fold,0,parts)
    np.testing.assert_equal(out[:,0,0],np.ones(len(programs.BASE)))
    np.testing.assert_equal(out[0,:,0],fold[fold!=0])
    for broken in (parts[:-1],parts+[parts[0]],[('01',parts[0][1][::-1],parts[0][2]),*parts[1:]]):
        with pytest.raises(ValueError):
            programs.crossfit(fold,0,broken)


def test_join_requires_exactly_one_valid_prediction_for_each_gene_and_method():
    from scripts import systems_egf_programs as issue
    fold = np.arange(12)%4
    parts = [(np.flatnonzero(fold==i),np.full((len(programs.NAMES),3,17),i)) for i in range(4)]
    p = issue.merge(fold,parts)
    np.testing.assert_equal(p[0,:,0],fold)
    for wrong in (parts[1:],parts[::-1],[*parts,parts[-1]]):
        with pytest.raises(ValueError):
            issue.merge(fold,wrong)


def test_parent_selection_confirms_lineage_and_identity():
    from scripts import systems_egf_programs as issue
    axes = {'genes':np.array(['A','B','C'])}
    ids = np.array([0,2])
    names = programs.basis.BASE
    prior = dict(**axes,ids=ids,names=np.array(names),log2_change=np.ones((len(names),2,17)))
    assert issue.select(prior,axes,ids,'01').shape==(len(programs.EARLIER),2,17)
    for key,value in [('genes',axes['genes'][::-1]),('ids',ids[::-1]),('names',names[:-1])]:
        with pytest.raises(AssertionError):
            issue.select({**prior,key:value},axes,ids,'01')
