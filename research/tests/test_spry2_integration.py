"""Only analytic scalar decay and coordinate tolerance mapping; no cell RHS."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from vhcell.expression_amounts import AmountCoordinates
from vhcell.spry2_integration import native_tolerances


def coordinates():
    return AmountCoordinates(['other','m_SPRY2'],['Cytoplasm']*2,{'Cytoplasm':5.25e-12},[1,.0006324961],['m_SPRY2'])


def test_exactly_one_native_tolerance_changes_before_amount_pushforward():
    coordinate=coordinates();tail=.0006324961*np.exp(-.000287375*86400)
    baseline=np.full(2,1e-12);chosen=native_tolerances(coordinate,tail)
    assert np.array_equal(chosen,np.array([1e-12,1e-18]))
    assert chosen[1]<=tail/1000
    assert coordinate.scaled_atol(chosen)[0]==coordinate.scaled_atol(baseline)[0]
    assert coordinate.scaled_atol(chosen)[1]==1e-18*coordinate.scales[1]
    for invalid in [0,-1,np.nan,np.inf,1e-16]:
        with pytest.raises(ValueError):native_tolerances(coordinate,invalid)


@pytest.mark.parametrize('rtol',[1e-7,1e-9])
def test_scalar_decay_positive_tail_is_resolved_without_clipping(rtol):
    coordinate=coordinates();initial=.0006324961;decay=.000287375
    times=np.array([0,360,720,1800,3600,7200,14400,28800,57600,86400.])
    exact=initial*np.exp(-decay*times);tail=exact[-1]
    atol=coordinate.scaled_atol(native_tolerances(coordinate,tail))[1]
    scale=coordinate.scales[1]
    solution=solve_ivp(lambda t,state:-decay*state,(0,times[-1]),[initial*scale],
        t_eval=times,method='BDF',rtol=rtol,atol=atol)
    assert solution.success and np.all(solution.y>0)
    observed=solution.y[0]/scale
    assert abs(observed[-1]-tail)/tail<.01
    assert np.max(abs(observed-exact)/(tail/100+1e-5*exact))<=1


def test_real_wrapper_passes_only_one_scaled_override_to_solver(monkeypatch):
    from types import SimpleNamespace
    from scipy.sparse import csr_matrix
    import vhcell.spry2_integration as wrapper
    from vhcell.three_gene_expression import EVENTS
    base=SimpleNamespace(species=('other','m_SPRY2'),initial_state=np.array([1.,.0006324961]))
    class Stub:
        def __init__(self):
            self.base=base;self.events=EVENTS;self.volume_litre=5.25e-12
            self.species=(*base.species,*['counter'+str(i) for i in range(6)])
            self.initial_state=np.r_[base.initial_state,np.zeros(6)]
            self.sparsity=csr_matrix((8,8))
        def __call__(self,time,state):return np.zeros(8)
    stub=Stub();seen={}
    def fake_solver(fun,span,initial,**kwargs):
        seen.update(kwargs);seen['initial']=initial.copy();seen['native']=fun.native
        return SimpleNamespace(success=True,t=np.array([0.,1.]),y=np.tile(initial[:,None],(1,2)),nfev=0,njev=0,nlu=0)
    monkeypatch.setattr(wrapper,'NativeBirthEvents',lambda *a:stub)
    monkeypatch.setattr(wrapper,'coordinates_from_sbml',lambda *a:coordinates())
    monkeypatch.setattr(wrapper,'BoundedSparseJacobian',lambda rhs:lambda t,y:csr_matrix((8,8)))
    monkeypatch.setattr(wrapper,'solve_ivp',fake_solver)
    answer=wrapper.simulate_spry2_events('unused',{},[0.,1.],EVENTS,rtol=1e-7,positive_tail=1.0420133952002829e-14)
    assert seen['native'] is stub and seen['method']=='BDF' and seen['rtol']==1e-7
    expected=np.full(8,1e-12*5.25e-21);expected[1]=1e-18*5.25e-21
    assert np.array_equal(seen['atol'],expected)
    assert np.array_equal(seen['initial'][:2],base.initial_state*5.25e-21)
    assert answer['SPRY2_native_absolute_tolerance_nM']==1e-18
