import numpy as np
import pytest

from vhcell.systems_cell import Circuit, kinase_input, simulate
from vhcell.systems_regulation import Evidence


def fixture():
    # A direct target, the same pathway through an intermediate, and a repressor.
    signals = {('MAPK1','B'):1., ('B','C'):-1.}
    control = {('MAPK1','A'):1., ('B','Y'):1., ('C','Z'):1., ('AKT1','D'):-1.}
    return Circuit(Evidence({},signals,control,{'A':40}, {'A':16000}, {'A':120}, {'A':1,'D':1}))


def test_no_input_is_exact_steady_state_and_all_branches_are_finite():
    net = fixture()
    zero = simulate(net, [0,5,20,60], np.array([[0,0,0],[60,0,0]]))
    assert all((v==0).all() for k,v in zero.items() if k != 'allocation')
    assert (zero['allocation']==1).all()
    active = simulate(net, [0,10,60], np.array([[0,0,0],[1,1,1],[60,1,1]]))
    assert np.isfinite(active['activity']).all()
    assert active['rna'][-1, net.genes.index('Y')] > 0
    assert active['rna'][-1, net.genes.index('Z')] < 0
    assert active['rna'][-1, net.genes.index('D')] < 0
    assert np.all(active['allocation'] > 0) and np.all(active['allocation'] <= 1.)
    assert active['allocation'][-1] < 1.
    without = simulate(net, [0,10,60], np.array([[0,0,0],[1,1,1],[60,1,1]]), mode='unlimited')
    assert without['protein'][-1,net.genes.index('A')] > active['protein'][-1,net.genes.index('A')]


def test_constant_boundary_matches_analytic_three_stage_response():
    net = fixture()
    steps = np.array([0., 10., 60., 120.])
    driver = np.array([[0.,2.,0.],[120.,2.,0.]])
    out = simulate(net, steps, driver, mode='unlimited', max_step=.25)
    rates = np.array([.1,np.log(2)/40,np.log(2)/120])
    amplitude = np.exp2(2*np.tanh(np.tanh(1.)))-1
    for i, stage in enumerate(('precursor','rna','protein')):
        weights = []
        for j,r in enumerate(rates[:i+1]):
            other = np.delete(rates[:i+1], j)
            weights.append(np.prod(other/(other-r)))
        expected = 1+amplitude*(1-np.exp(-np.outer(steps,rates[:i+1]))@weights)
        np.testing.assert_allclose(np.exp2(out[stage][:,net.genes.index('A')]), expected,
                                   atol=1.e-5, rtol=0)


def test_branch_removal_and_no_processing_delay():
    net = fixture()
    driver = np.array([[0,0,0],[1,2,0],[80,2,0]])
    silenced = simulate(net,[0,15,80],driver,mode='no_erk')
    assert np.array_equal(silenced['rna'], np.zeros_like(silenced['rna']))
    immediate = simulate(net,[0,15,80],driver,mode='instant')
    lagged = simulate(net,[0,15,80],driver)
    assert immediate['rna'][1,net.genes.index('A')] > lagged['rna'][1,net.genes.index('A')]
    with pytest.raises(ValueError):
        simulate(net,[0,81],driver)
    with pytest.raises(ValueError):
        simulate(net,[0,3,2],driver)


def test_boundary_ratios_use_mock_and_keep_late_samples_on_correct_clock():
    def pair(k):
        return {'ppERK_nmol':[1,k], 'ppAKT_nmol':[1,k**2]}
    early = {'sbml_sha256':'test','minutes':[0,300],
             'arms':{'vehicle':{'mock':pair(2),'EGF':pair(4)}}}
    late = {'sbml_sha256':'test','cohorts':{'18':{'minutes':[0,240,480],
             'by_EGF_ng_ml':{'0':{'S473_known':[2,4,8],'ppERK':[4,2,2]},
                             '10':{'S473_known':[2,4,16],'ppERK':[4,2,1]}}}}}
    got = kinase_input(early,late)
    np.testing.assert_allclose(got, [[0,0,0],[300,1,2],[480,-1,1]])
    late['sbml_sha256'] = 'mismatch'
    with pytest.raises(ValueError):
        kinase_input(early,late)
