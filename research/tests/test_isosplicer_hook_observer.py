"""Synthetic callback/graph tests only; no isosplicer or LM code is executed."""
import importlib.util
import ast
import hashlib
from pathlib import Path
import numpy as np
import pytest

SPEC=importlib.util.spec_from_file_location('hook_observer',Path(__file__).parents[1]/'src/vhcell/isosplicer_hook_observer.py')


@pytest.fixture
def observer():
    module=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(module);return module


def graph():
    return {'species':['DA','DB','u1'], 'initial':[1000,1000,3050000],
        'S':[[-1,1,0],[1,-1,0],[0,0,1]],'D':[[1,0,0],[0,1,0],[0,0,0]],
        'types':[1,1,0], 'rates':[10.,10.,1.]}


def test_source_selection_authenticates_class_without_executing_it(observer):
    names=['__init__','restart','hookSimulation','resolveSplicing','updateTranscription','getIdx']
    source=('import lm\nimport numpy as np\nclass SplicingSolver(lm.GillespieDSolver):\n'+
        ''.join(' def '+name+'(self):\n  raise AssertionError("must not execute")\n' for name in names)).encode()
    node=observer.source_solver_definition(source,hashlib.sha256(source).hexdigest())
    assert isinstance(node,ast.ClassDef) and node.name=='SplicingSolver'
    with pytest.raises(ValueError):observer.source_solver_definition(source,'wrong')
    wrong=source.replace(b'lm.GillespieDSolver',b'unknown.Factory')
    with pytest.raises(ValueError):observer.source_solver_definition(wrong,hashlib.sha256(wrong).hexdigest())
    executable=source+b'\nraise AssertionError("unsafe top level")\n'
    with pytest.raises(ValueError):observer.source_solver_definition(executable,hashlib.sha256(executable).hexdigest())
    keyword_call=source.replace(b'def restart(self):',b'def restart(self, *, unexpected=run()):')
    with pytest.raises(ValueError):observer.source_solver_definition(keyword_call,hashlib.sha256(keyword_call).hexdigest())


def test_graph_bound_covers_five_million_events_and_open_reset(observer):
    certificate=observer.count_envelope(**graph(),reset_targets={'u1':12200000},horizon=232,event_cap=5000000)
    assert certificate['hook_count_cap']==234
    assert certificate['upper_bounds']==[5001234,5001234,17200234]
    assert certificate['dummy_total']==2000 and certificate['dummy_propensity']==20000.
    assert certificate['all_bounds_fit_signed_int32'] is True


@pytest.mark.parametrize('change',[{'initial':[1000,1000,2**31]},
    {'S':[[-2,1,0],[1,-1,0],[0,0,1]]}, {'types':[1,1,2]},
    {'D':[[0,0,0],[1,1,0],[0,0,0]]}, {'rates':[0.,10.,1.]},
    {'S':[[-1,1,1],[1,-1,0],[0,0,0]]}])
def test_invalid_or_unproved_graph_fails_closed(observer,change):
    inputs=graph();inputs.update(change)
    with pytest.raises(ValueError):observer.count_envelope(**inputs,reset_targets={'u1':12200000},horizon=232,event_cap=5000000)


def test_huge_event_bound_is_not_called_safe(observer):
    with pytest.raises(ValueError):observer.count_envelope(**graph(),reset_targets={},horizon=232,event_cap=2**31)


class FakeSource:
    def __init__(self):
        self.pmap=['DA','DB','m_gene_Ab','u1'];self.genes={'gene':{'mID':1,'isoforms':[['A','b']]}}
        self.storage=np.array([1000,1000,0,3050000],dtype=np.uintc);self.source_calls=0
    def getSpeciesCountView(self):return self.storage.view()
    def hookSimulation(self,time):
        self.source_calls+=1;self.counts=self.getSpeciesCountView()
        self.counts[2]+=1;self.counts[3]=12200000
        self.genes['gene']['trscStates']={'1':{'position':33,'lastSite':'A','lastTrscPos':1}}
        return 1


def wrapper(observer,source=FakeSource):
    return observer.observed_solver_class(source,np,['DA','DB','m_gene_Ab','u1'],
        [5001234,5001234,5000235,17200234],{'u1':12200000},232)


def test_wrapper_calls_source_once_preserves_mutations_and_copies_only(observer):
    solver=wrapper(observer)();assert solver.onBeginTrajectory()==0
    assert solver.hookSimulation(.001)==1;assert solver.source_calls==1
    assert solver.storage.tolist()==[1000,1000,1,12200000]
    hook=solver.observation['hooks'][0]
    assert hook['before']==[1000,1000,0,3050000]
    assert hook['after']==[1000,1000,1,12200000]
    assert hook['open_factor_changes']=={'u1':{'before':3050000,'after':12200000,'source_reset_target':12200000}}
    assert hook['source_restart_branch_entered'] is True
    assert hook['trsc_states_after']=={'gene':{'1':{'position':33,'lastSite':'A','lastTrscPos':1}}}
    solver.genes['gene']['trscStates']['1']['position']=99
    assert hook['trsc_states_after']['gene']['1']['position']==33
    solver.storage[2]=99
    assert hook['after'][2]==1
    assert solver.onEndTrajectory()==0 and solver.observation['end_counts'][2]==99


def test_late_first_hook_fails_without_injecting_restart(observer):
    solver=wrapper(observer)()
    with pytest.raises(ValueError):solver.hookSimulation(1.9)
    assert solver.source_calls==0 and solver.observation['error']


def test_dummy_sum_is_checked_inside_each_callback(observer):
    class BrokenDummy(FakeSource):
        def hookSimulation(self,time):
            super().hookSimulation(time);self.storage[0]=1100;return 1
    solver=wrapper(observer,BrokenDummy)()
    with pytest.raises(ValueError):solver.hookSimulation(.1)
    assert solver.observation['invalid_counts_in_callback'][:2]==[1100,1000]


def test_zero_source_return_is_not_replaced_with_refresh(observer):
    class WrongReturn(FakeSource):
        def hookSimulation(self,time):super().hookSimulation(time);return 0
    solver=wrapper(observer,WrongReturn)()
    with pytest.raises(ValueError):solver.hookSimulation(.1)
    assert solver.source_calls==1 and solver.observation['hooks'][0]['source_return']==0


def test_multiple_transcript_copies_are_outside_bound_scope(observer):
    class Multiple(FakeSource):
        def __init__(self):super().__init__();self.genes['gene']['mID']=2
    with pytest.raises(ValueError):wrapper(observer,Multiple)()


def test_distinct_isoform_entries_cannot_increment_the_same_counter_twice(observer):
    class Duplicate(FakeSource):
        def __init__(self):super().__init__();self.genes['gene']['isoforms']=[['A','b'],['Ab']]
    with pytest.raises(ValueError):wrapper(observer,Duplicate)()


def test_unsigned_view_must_still_fit_stored_signed_int32_envelope(observer):
    class TooLarge(FakeSource):
        def hookSimulation(self,time):self.source_calls+=1;self.storage[3]=2**31;return 1
    solver=wrapper(observer,TooLarge)()
    with pytest.raises(ValueError):solver.hookSimulation(.1)
    assert solver.observation['error']


def test_only_callbacks_copy_counts_and_native_boundary_contract_is_preserved(observer):
    class AddedBoundary(FakeSource):
        def onEndTrajectory(self):return 7
    with pytest.raises(ValueError):wrapper(observer,AddedBoundary)


def test_completed_grid_is_distinct_from_step_limit_and_absorbing_fill(observer):
    certificate=observer.count_envelope(**graph(),reset_targets={},horizon=232,event_cap=5000000)
    report={'begin_calls':1,'end_calls':1,'error':None,'hooks':[{'time':.1,'source_return':1}]}
    assert observer.require_completed_horizon(list(range(233)),report,certificate)['completed_source_horizon']==232
    for times in [list(range(214))+[213.5],list(range(233))+[231.9],[0,232]]:
        with pytest.raises(ValueError):observer.require_completed_horizon(times,report,certificate)
    broken=dict(certificate,dummy_propensity=0.)
    with pytest.raises(ValueError):observer.require_completed_horizon(list(range(233)),report,broken)
