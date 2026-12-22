"""Study 699. Test the direction of removal and biological rest with complete coupling."""
import numpy as np
from test_systems_site_cell import small
from scripts.systems_processing_issue import integrate


def test_removal_preserves_rest_and_is_propagated_to_assembly():
    net,_,_,_,links = small()
    clock=np.array([0.,20.,40.,60.,120.,240.,480.,1440.,2880.])
    onset=np.zeros((7,len(clock)))
    lag=np.full(7,12.)
    loss=np.zeros((7,2))
    rest=integrate(net,links,clock,onset,lag,.27,loss,1)
    for k in ('precursor','rna','protein','engaged'):
        np.testing.assert_allclose(rest[k],0.,atol=1.e-12)
    loss[:,1]=.45
    small_step=integrate(net,links,clock,onset,lag,.27,loss,2)
    full=integrate(net,links,clock,onset,lag,.27,loss,1)
    np.testing.assert_equal(full['precursor'],0.)
    assert (full['rna'][-1]>0.).all() and (full['protein'][-1]>0.).all()
    for k in ('rna','protein'):
        np.testing.assert_allclose(full[k],small_step[k],atol=.005)
