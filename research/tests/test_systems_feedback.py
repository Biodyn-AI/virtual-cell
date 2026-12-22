import numpy as np
import pytest

from vhcell.systems_cell import Circuit, simulate
from vhcell.systems_feedback import bounded_circuit
from vhcell.systems_regulation import Evidence


def example():
    # A and B reinforce each other. C receives a feed-forward input.
    # D affects A only through the global translation constraint.
    signals = {('MAPK1','A'):1., ('B','A'):1., ('A','B'):-1., ('B','C'):1.}
    transcription = {('A','A'):1., ('C','D'):1., ('C','E'):-1., ('AKT1','D'):1.}
    return Evidence({},signals,transcription,{'A':1,'D':1},{},{'A':1,'D':1},{'D':1})


def test_capacity_path_closes_a_cycle_but_not_the_terminal_readout():
    ev = example()
    net, info = bounded_circuit(ev)
    old = Circuit(ev)
    idx, gene = net.nodes.index, net.genes.index
    assert net.signals[idx('A'),idx('MAPK1')] == old.signals[idx('A'),idx('MAPK1')]
    assert net.signals[idx('A'),idx('B')] == pytest.approx(.55)
    assert net.signals[idx('B'),idx('A')] == pytest.approx(-.55)
    assert net.signals[idx('C'),idx('B')] == pytest.approx(.55)
    assert net.regulation[gene('D'),idx('C')] == pytest.approx(.2)
    assert net.regulation[gene('E'),idx('C')] == -1.
    assert info['largest_component'] == 6
    assert info['signals']['changed'] == 3
    assert info['regulation']['changed'] == 2


def test_opening_resource_path_preserves_downstream_signal_strength():
    ev = example()
    ev.demand.clear()
    ev.demand['A'] = 1.
    local,_ = bounded_circuit(ev)
    uniform,_ = bounded_circuit(ev, 'global_cap')
    i,j = local.nodes.index('C'), local.nodes.index('B')
    assert local.signals[i,j] == 1.
    assert uniform.signals[i,j] == pytest.approx(.55)
    assert np.array_equal(local.signals.toarray()[:,local.clamps],
                          uniform.signals.toarray()[:,local.clamps])


def test_rest_and_decay_after_washout_with_translation_and_protein_feedback():
    net,_ = bounded_circuit(example())
    clocks = [0,20,60,1440,2880]
    driver = np.array([[0,0.,0.],[1,1.,1.],[20,1.,1.],[21,0.,0.],[2880,0.,0.]])
    out = simulate(net,clocks,driver)
    assert np.max(abs(out['activity'][1])) > .1
    assert out['allocation'][1] < 1
    assert np.max(abs(out['activity'][-1])) < 1.e-10
    assert abs(out['protein'][-1,net.genes.index('A')]) < 1.e-10
    zero = simulate(net,clocks,driver,mode='zero')
    assert (zero['rna']==0).all() and (zero['protein']==0).all()


@pytest.mark.parametrize('mode',['full','shuffle_targets','shuffle_signals','global_cap'])
def test_all_recurrent_submatrices_obey_bound_and_retain_signed_edges(mode):
    ev = example()
    base = Circuit(ev)
    net, info = bounded_circuit(ev, mode)
    for name,limit in [('signals',.55),('regulation',.2)]:
        assert info[name]['max_after'] <= limit+1.e-12
        old, revised = getattr(base,name),getattr(net,name)
        np.testing.assert_array_equal(np.sort(np.sign(old.data)),np.sort(np.sign(revised.data)))
    with pytest.raises(ValueError):
        bounded_circuit(ev,'unknown')
