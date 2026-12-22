"""Synthetic tests for the study 606 context and kinase dynamics."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from vhcell.systems_adaptation import compile_network, simulate as simulate_601
from vhcell.systems_context import (
    MODES, abundance, competing_response, contextualize, reweight, simulate, translate_table,
)
from vhcell.systems_regulation import Evidence


def fixture():
    evidence = Evidence({}, {('MAPK1','B'):1., ('MAPK3','B'):1., ('AKT1','C'):-1.,
                             ('B','B'):1., ('B','C'):1., ('C','B'):-1., ('D','B'):-1.},
                        {('B','T'):1., ('C','T'):-1., ('MAPK1','U'):.5},
                        {'T':1.,'U':2.}, {'T':2000.}, {'T':.25,'U':1.}, {})
    net = compile_network(evidence)
    channels = np.full((len(net.nodes),3),np.nan)
    for name,val in [('MAPK1',1.8),('MAPK3',.2),('B',1.5),('C',0.),('D',.5)]:
        channels[net.nodes.index(name)] = val
    times = np.array([0., .5, 2., 6., 12., 35.])
    driver = np.array([[0.,0.,0.],[.25,2.,-1.],[2.,1.,.5],[20.,0.,0.],[35.,0.,0.]])
    return evidence, net, channels, times, driver


def test_identifiers_and_rank_ties():
    catalog = {g:(g+'0',{g+'1'}) for g in 'ABCDEF'}
    # A measured zero is different from an unavailable entry.
    rows = [('A0','A',0.), ('B0','B',7.), ('C0','C',7.), ('D0','D',12.),
            ('E0','E',1.), ('F0','E',20.), ('X0','F',6.)]
    values = translate_table(rows,catalog,False)
    assert set(values)==set('ABCD')
    np.testing.assert_allclose([values[k] for k in 'ABCD'],[0.,2./3,2./3,5./3])
    protein = [('A1-2','A',6.), ('B1','B',8.), ('B1-2','B',8.), ('D1','C',1.),
               ('F1','F',0.)]
    assert translate_table(protein,catalog,True)=={'A':1.}
    assert translate_table([('A0','A',5.), ('A0','X',1.), ('B0','B',1.)],catalog,False)=={'B':1.}
    with pytest.raises(ValueError):
        translate_table([('A0','A',-1.)],catalog,False)


def test_missing_channels_and_source_controls():
    channels = np.array([[np.nan,np.nan,np.nan],[0.,np.nan,1.],[1.5,1.25,1.75]])
    np.testing.assert_allclose(abundance(channels,'full'),[1.,.5,1.5])
    np.testing.assert_allclose(abundance(channels,'parental_only'),[1.,0.,1.375])
    np.testing.assert_allclose(abundance(channels,'protein_only'),[1.,1.,1.75])
    np.testing.assert_allclose(abundance(channels,'neutral'),1.)
    with pytest.raises(ValueError):
        abundance(np.array([[2.5,0.,0.]]),'full')


def test_capacity_is_capped_but_never_refilled():
    matrix = csr_matrix([[.2,-.4,0.],[.1,0.,0.],[0.,.5,-.5],[0.,0.,0.]])
    changed = reweight(matrix,np.array([0.,2.,.5]))
    np.testing.assert_allclose(changed.toarray(),[[0.,-.6,0.],[0.,0.,0.],[0.,.8,-.2],[0.,0.,0.]])
    np.testing.assert_array_equal(reweight(matrix,np.ones(3)).toarray(),matrix.toarray())


def test_odd_response_matches_literal_scalar_and_linear_limit():
    matrix = csr_matrix([[.3,-.6,0.],[0.,0.,1.],[0.,0.,0.]])
    z = np.array([1.,-2.,.5])
    h = competing_response(matrix)
    want = .5*np.log2((.1+.3*2+.6*4)/(.1+.3/2+.6/4))
    np.testing.assert_allclose(h(z),[want,.5,0.])
    np.testing.assert_allclose(h(-z),-h(z),atol=1.e-14)
    np.testing.assert_allclose(h(z*1.e-6)/1.e-6,matrix@z,atol=1.e-10)
    np.testing.assert_array_equal(h(np.zeros(3)),0.)


def test_group_separation_modes_and_shuffle_assignment():
    _,net,channels,*_ = fixture()
    full = contextualize(net,channels,'full')
    assert full.signal[net.nodes.index('B'),net.nodes.index('MAPK1')]==pytest.approx(.45)
    assert full.signal[net.nodes.index('B'),net.nodes.index('MAPK3')]==pytest.approx(.05)
    assert full.transcription[0,net.nodes.index('C')]==0.
    for mode in ('neutral','promoter_only'):
        np.testing.assert_array_equal(contextualize(net,channels,mode).signal.toarray(),net.signal.toarray())
    for mode in ('neutral','routing_only'):
        np.testing.assert_array_equal(contextualize(net,channels,mode).transcription.toarray(),
                                      net.transcription.toarray())
    for mode in MODES:
        changed = contextualize(net,channels,mode)
        assert changed.max_recurrent<=.65+1.e-12
        assert changed.max_signal<=1.+1.e-12 and changed.max_transcription<=1.+1.e-12
        np.testing.assert_array_equal(changed.signal.toarray(),contextualize(net,channels,mode).signal.toarray())
        assert np.all(changed.signal[changed.clamps].toarray()==0.)
    with pytest.raises(ValueError):
        contextualize(net,channels,'bad')
    with pytest.raises(ValueError):
        contextualize(net,channels[:2],'full')


def test_limits_reversal_and_precise_baseline():
    evidence,net,channels,times,driver = fixture()
    baseline = simulate_601(evidence,times,driver)
    neutral = simulate(net,times,driver,'linear_context')
    for key in ('minutes','genes'):
        np.testing.assert_array_equal(baseline[key],neutral[key])
    for key in ('rna','protein'):
        np.testing.assert_allclose(baseline[key],neutral[key],atol=1.e-13)
    for mode in MODES:
        model = contextualize(net,channels,mode)
        positive = simulate(model,times,driver,mode)
        negative = simulate(model,times,driver*[1,-1,-1],mode)
        for key in ('rna','protein'):
            assert positive[key].shape==(len(times),2)
            np.testing.assert_allclose(positive[key],-negative[key],atol=1.e-12)
            if mode=='zero':
                np.testing.assert_array_equal(positive[key],0.)
    with pytest.raises(ValueError):
        simulate(net,times,driver[:-1],'full')
    with pytest.raises(ValueError):
        simulate(net,times[::-1],driver,'full')
    with pytest.raises(ValueError):
        simulate(net,times,driver,'bad')
