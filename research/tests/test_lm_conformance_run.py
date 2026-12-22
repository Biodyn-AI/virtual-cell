"""Direct-engine fixture guards only; never import lm/pyLM/h5py or run SSA."""
import importlib.util
import copy
import math
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location('lm_fixture', Path(__file__).parents[1]/'scripts/reproduce_lm_conformance.py')
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_fixed_toy_operator_has_inert_scratch_and_no_initial_gate_activity():
    spec = runner.case_spec('repeat_a')
    assert spec['species'] == ['Clock', 'Gate', 'Product', 'Scratch']
    assert spec['initial_counts'] == [0, 0, 0, 0]
    assert spec['stoichiometry'] == [[1, 0], [0, -1], [0, 1], [0, 0]]
    assert spec['dependency'] == [[0, 0], [0, 1], [0, 0], [0, 0]]
    assert spec['write_interval_s'] > 0 and spec['seed'] > 0
    assert runner.case_spec('refresh0')['hook_return'] == 0
    assert runner.case_spec('refresh1')['hook_return'] == 1


def test_tau_horizons_use_exact_binary64_neighbors_without_guessing_endpoint():
    assert runner.tau_horizons(.25) == [math.nextafter(.25, -math.inf), .25, math.nextafter(.25, math.inf)]
    for tau in [0., -1., math.nan, math.inf, 5.]:
        with pytest.raises(ValueError): runner.tau_horizons(tau)


def test_source_unsafe_zero_write_or_seed_and_overflow_counts_rejected():
    for key, value in [('seed',0), ('write_interval_s',0.), ('hook_interval_s',0.), ('max_steps',0), ('initial_counts',[0,0,0,2**31])]:
        spec = runner.case_spec('repeat_a'); spec[key] = value
        with pytest.raises(ValueError): runner.validate_case(spec)


def test_native_execution_is_closed_until_actual_built_files_and_frozen_protocol():
    for plan in [{}, {'status':'DRAFT_NOT_EXECUTABLE'}, {'status':'FROZEN_ROOT_REVIEWED','native_import_or_run_authorized':False}]:
        with pytest.raises(ValueError): runner.validate_protocol(plan)


class ToyBase:
    def __init__(self): self.backing = np.zeros(4, dtype=np.uintc)
    def getSpeciesCountView(self): return self.backing.view()


def test_live_callback_views_write_scratch_and_keep_copies_only():
    native = type('ToyAPI', (), {'GillespieDSolver': ToyBase})
    callback = runner.callback_class(native, np, runner.case_spec('view'))()
    assert callback.onBeginTrajectory() == 0
    callback.backing[0] = 1
    assert callback.hookSimulation(.1) == 0
    assert callback.backing.tolist() == [1,0,0,17]
    assert callback.onEndTrajectory() == 0
    callback.backing[0] = 99
    assert callback.report['end_counts'] == [1,0,0,17]
    assert callback.report['hooks'][0]['before'] == [1,0,0,0]
    assert callback.report['error'] is None
    assert runner.callback_complete(callback.report)


def test_refresh_branches_make_identical_safe_gate_change_and_distinct_returns():
    native = type('ToyAPI', (), {'GillespieDSolver': ToyBase})
    callbacks = [runner.callback_class(native,np,runner.case_spec(mode))() for mode in ['refresh0','refresh1']]
    for callback in callbacks: callback.onBeginTrajectory(); callback.backing[0] = 1
    assert [c.hookSimulation(.1) for c in callbacks] == [0,1]
    assert callbacks[0].backing.tolist() == callbacks[1].backing.tolist() == [1,1,0,0]


def test_owning_or_signed_array_does_not_masquerade_as_borrowed_unsigned_view():
    class Owning(ToyBase):
        def getSpeciesCountView(self): return np.zeros(4,dtype=np.uintc)
    native=type('ToyAPI',(),{'GillespieDSolver':Owning})
    callback=runner.callback_class(native,np,runner.case_spec('view'))()
    callback.onBeginTrajectory()
    assert callback.report['error'] and not runner.callback_complete(callback.report)
    assert callback.backing.tolist() == [0,0,0,0]


def test_missing_end_callback_or_swallowed_native_error_cannot_pass():
    assert not runner.callback_complete({'begin_calls':1,'end_calls':0,'error':None})
    assert not runner.callback_complete({'begin_calls':1,'end_calls':1,'error':'native callback failed'})


def test_exact_horizon_contract_uses_callback_counts_not_a_fabricated_HDF5_endpoint():
    runner.check_horizon_results([0,0,1],[0,0,1])
    with pytest.raises(ValueError): runner.check_horizon_results([0,1,1],[0,0,1])


def test_numeric_repeatability_is_about_arrays_not_whole_HDF5_bytes():
    first={'counts':[[0,0,0,0],[1,0,0,0]],'times':[0.,.05]}
    runner.check_repeatability(first,dict(first))
    with pytest.raises(ValueError): runner.check_repeatability(first,{'counts':first['counts'],'times':[0.,.06]})
    with pytest.raises(ValueError): runner.check_repeatability(first,{'counts':first['counts'],'times':[-0.,.05]})


def test_both_fresh_native_views_must_have_unsigned_dtype():
    class Mixed(ToyBase):
        def __init__(self): super().__init__(); self.calls = 0
        def getSpeciesCountView(self):
            self.calls += 1
            return self.backing.view(np.intc if self.calls % 2 == 0 else np.uintc)
    native=type('ToyAPI',(),{'GillespieDSolver':Mixed})
    callback=runner.callback_class(native,np,runner.case_spec('view'))()
    callback.onBeginTrajectory()
    assert callback.report['error']


def test_direct_model_builder_uses_source_species_major_matrix_layout():
    class Reaction:
        def set_type(self,value):self.kind=value
        def add_rate_constant(self,value):self.rate=value
    class Model:
        def __init__(self):self.initial=[];self.reactions=[];self.S=[];self.D=[]
        def set_number_species(self,n):self.n=n
        def set_number_reactions(self,n):self.r=n
        def add_initial_species_count(self,n):self.initial.append(n)
        def add_reaction(self):self.reactions.append(Reaction())
        def mutable_reaction(self,i):return self.reactions[i]
        def add_stoichiometric_matrix(self,n):self.S.append(n)
        def add_dependency_matrix(self,n):self.D.append(n)
    model=runner.reaction_model(type('API',(),{'ReactionModel':Model}),runner.case_spec('repeat_a'))
    assert (model.n,model.r,model.initial)==(4,2,[0]*4)
    assert model.S==[1,0,0,-1,0,1,0,0]
    assert model.D==[0,0,0,1,0,0,0,0]
    assert [(r.kind,r.rate) for r in model.reactions]==[(0,10.),(1,100.)]


def hdf_facts(name='repeat_a'):
    spec=runner.case_spec(name)
    return {'species_count':4,'reaction_count':2,'SpeciesNames_present':False,
        'initial_counts':[0]*4,'reaction_types':[0,1],'rates':[10.,100.],
        'rate_padding_all_nan':True,'rate_constants_shape':[2,10],
        'stoichiometry':spec['stoichiometry'],'dependency':spec['dependency'],
        'dtypes':{'initial':'<u4','types':'<u4','rates':'<f8','S':'<i4','D':'<u4','counts':'<i4','times':'<f8'},
        'parameters':runner.parameters(spec),'counts':[[0]*4]+[[1,0,0,0] for _ in range(100)],
        'times':[i*.05 for i in range(101)]}


def test_native_hdf5_contract_has_signed_records_unsigned_initials_and_nan_padding():
    runner.check_hdf5(runner.case_spec('repeat_a'),hdf_facts())
    for key,value in [('SpeciesNames_present',True),('rate_padding_all_nan',False),
                      ('rates',[10.,99.]),('initial_counts',[0,1,0,0])]:
        facts=hdf_facts();facts[key]=value
        with pytest.raises(ValueError):runner.check_hdf5(runner.case_spec('repeat_a'),facts)
    facts=hdf_facts();facts['dtypes']['counts']='<u4'
    with pytest.raises(ValueError):runner.check_hdf5(runner.case_spec('repeat_a'),facts)


def test_hdf5_counts_and_time_grid_fail_closed_without_clipping_or_endpoint_invention():
    for counts,times in [([[0]*4,[-1,0,0,0]],[0.,.05]),
                         ([[0]*4,[1,0,0,0]],[0.,float('nan')]),
                         ([[0]*4,[1,0,0,0]],[0.,.051]),
                         ([[0]*4,[1,0,0,0]],[0.,6.])]:
        facts=hdf_facts();facts['counts']=counts;facts['times']=times
        with pytest.raises(ValueError):runner.check_hdf5(runner.case_spec('repeat_a'),facts)
    spec=runner.case_spec('baseline');facts=hdf_facts();facts['parameters']=runner.parameters(spec)
    facts['times']=[0.,.037];facts['counts']=[[0]*4,[1,0,0,0]]
    runner.check_hdf5(spec,facts)  # Source appends the actual step-limited time.


def test_each_native_parameter_must_match_exact_declared_case_text():
    facts=hdf_facts();facts['parameters']['seed']='0'
    with pytest.raises(ValueError):runner.check_hdf5(runner.case_spec('repeat_a'),facts)


def test_loaded_library_receipt_is_observation_not_a_new_import_and_detects_byte_changes(tmp_path):
    library=tmp_path/'libexample.so';library.write_bytes(b'ELF fixture')
    facts=runner.file_receipts([library])
    runner.authenticate_files(facts)
    library.write_bytes(b'changed')
    with pytest.raises(ValueError):runner.authenticate_files(facts)


def test_reader_environment_does_not_inherit_native_loader_or_wheel_paths():
    runtime={'environment':{'LD_LIBRARY_PATH':'/lm/HDF5-1.10','PYTHONPATH':'/lm/python_modules'},
             'python':'/private/python/bin/python'}
    reader={'python':'/shared/python','import_path':'/reader/site-packages'}
    env=runner.reader_environment(reader,'/unchanged/home')
    assert env['HOME']=='/unchanged/home'
    assert env['PYTHONPATH']=='/reader/site-packages'
    assert 'LD_LIBRARY_PATH' not in env and '/lm/' not in str(env)


def complete_fixture():
    tau=.037;engine={'tau':tau,'cases':{}};reader={'cases':{}}
    for name in runner.CASES:
        spec=runner.case_spec(name,tau if name in ['crossing'] or name.startswith('horizon_') else None)
        end=[1,0,0,0];hooks=[{'time':tau,'before':[1,0,0,0],'after':[1,0,0,0]}]
        if name=='view':end[3]=17;hooks[0]['after'][3]=17
        if name=='refresh0':end[1]=1;hooks[0]['after'][1]=1
        if name=='refresh1':end[2]=1;hooks[0]['after'][1]=1
        if name in ['horizon_before','horizon_equal']:end=[0]*4;hooks=[]
        callback={'begin_calls':1,'end_calls':1,'begin_counts':[0]*4,'end_counts':end,'hooks':hooks,'error':None}
        engine['cases'][name]={'spec':spec,'callback':callback}
        facts=hdf_facts();facts['parameters']=runner.parameters(spec)
        if spec['max_steps']==1:facts['counts']=[[0]*4,end];facts['times']=[0.,tau]
        else:facts['counts']=[[0]*4]+[list(end) for _ in range(100)]
        if name in ['horizon_before','horizon_equal']:facts['counts']=[[0]*4];facts['times']=[0.]
        reader['cases'][name]=facts
    return engine,reader


def test_assessment_requires_actual_independent_return_refresh_and_event_horizon_outcomes():
    engine,reader=complete_fixture();summary=runner.assess(engine,reader)
    assert summary['passed'] and summary['horizon_event_counts']==[0,0,1]
    assert summary['external_index_to_name']==runner.SPECIES
    for mode in ['swallowed_callback','no_refresh_effect','early_horizon_event','lost_scratch']:
        a,b=copy.deepcopy(engine),copy.deepcopy(reader)
        if mode=='swallowed_callback':a['cases']['view']['callback']['end_calls']=0
        if mode=='no_refresh_effect':a['cases']['refresh1']['callback']['end_counts']=[1,1,0,0]
        if mode=='early_horizon_event':a['cases']['horizon_equal']['callback']['end_counts'][0]=1
        if mode=='lost_scratch':b['cases']['view']['counts'][-1][3]=0
        with pytest.raises(ValueError):runner.assess(a,b)


def test_exact_toy_operator_and_seed_cannot_drift():
    for key,value in [('seed',17),('reaction_types',[1,1]),('stoichiometry',[[0,0]]*4),('dependency',[[0,0]]*4)]:
        spec=runner.case_spec('repeat_a');spec[key]=value
        with pytest.raises(ValueError):runner.validate_case(spec)


def test_oversized_hdf5_dataset_is_rejected_before_any_read():
    class Dataset:
        size=2**30
        dtype=np.dtype('<f8')
        def __getitem__(self,key):raise AssertionError('Oversized array must not be read')
    with pytest.raises(ValueError,match='Bounded'):runner.bounded_array(Dataset())


def test_private_footprint_counts_alias_text_without_following_borrowed_tree(tmp_path):
    borrowed=tmp_path/'borrowed';borrowed.mkdir();(borrowed/'large').write_bytes(b'x'*1000)
    private=tmp_path/'private';private.mkdir();(private/'own').write_bytes(b'abc')
    (private/'alias').symlink_to(borrowed,target_is_directory=True)
    assert runner.private_bytes(private)==3+(private/'alias').lstat().st_size


def frozen_toy_plan():
    prefix='/run/user/1000/vhcell-lm-build-fixture'
    files={prefix+'/build/'+name:{'bytes':1,'sha256':'a'*64} for name in ['lm.py','_pythonlm.so']}
    files['/payload/libhdf5_serial.so.103']={'bytes':1,'sha256':'b'*64}
    pins={key:'c'*64 for key in runner.REQUIRED_INPUTS}
    pins['models/isosplicer_lm_conformance_draft_v1.json']=runner.BASE_SHA
    pins['results/isosplicer_lm_conformance_source_v1.json']=runner.SOURCE_SHA
    return {'status':'FROZEN_ROOT_REVIEWED','native_import_or_run_authorized':True,
        'action':'direct_lm_conformance','candidate_commit':runner.CANDIDATE,
        'base_draft_sha256':runner.BASE_SHA,'source_receipt_sha256':runner.SOURCE_SHA,
        'limits':runner.LIMITS,'cases':runner.CASES,'external_index_to_name':runner.SPECIES,
        'SpeciesNames_policy':'OMITTED_DIRECT_NATIVE_EXPLICIT_INDEX_MAP',
        'input_sha256':pins,'resource_phase':'results/resource_budget_phase_v4.json',
        'watched_private_prefixes':[prefix],
        'runtime':{'python':prefix+'/python/bin/python','private_prefix':prefix,
            'import_paths':[prefix+'/python_modules'],'environment':{'PYTHONPATH':prefix+'/python_modules','LD_LIBRARY_PATH':prefix+'/lib'},
            'files_sha256':files,'build_receipt':'results/failed_original_build.json','build_receipt_sha256':'d'*64,
            'binding_validation_receipt':'results/accepted_postbuild.json','binding_validation_receipt_sha256':'f'*64},
        'reader':{'python':str(runner.ROOT/'.venv/bin/python'),'import_path':str(runner.ROOT/'artifacts/tools/hdf5_reader_v1/site-packages'),
            'files_sha256':{'/reader/file':{'bytes':1,'sha256':'e'*64}}}}


def test_frozen_contract_requires_both_real_runtime_and_separate_reader_pins():
    plan=frozen_toy_plan();runner.validate_protocol(plan)
    mutations=[('reader',{}),('resource_phase',''),('watched_private_prefixes',[])]
    for key,value in mutations:
        altered=copy.deepcopy(plan);altered[key]=value
        with pytest.raises(ValueError):runner.validate_protocol(altered)
    for module in ['lm.py','_pythonlm.so']:
        altered=copy.deepcopy(plan)
        altered['runtime']['files_sha256']={key:value for key,value in altered['runtime']['files_sha256'].items() if not key.endswith('/'+module)}
        with pytest.raises(ValueError):runner.validate_protocol(altered)
    altered=copy.deepcopy(plan);altered['reader']['python']=plan['runtime']['python']
    with pytest.raises(ValueError):runner.validate_protocol(altered)


def test_native_count_ownership_is_checked_beyond_integer_dtype():
    facts=hdf_facts();facts['counts'][-1][2]=7
    with pytest.raises(ValueError):runner.check_hdf5(runner.case_spec('repeat_a'),facts)


def test_live_process_cpu_is_counted_before_worker_reaping(tmp_path):
    proc=tmp_path/'123';proc.mkdir()
    # Fields after the final ')' start at state (field3); utime/stime14/15.
    fields=['S']+['0']*10+['250','75']+['0']*10
    (proc/'stat').write_text('123 (worker name) '+' '.join(fields))
    assert runner.process_cpu_seconds([123],tmp_path,100)==3.25
    assert runner.process_cpu_seconds([999],tmp_path,100)==0.


def test_original_failed_build_and_accepted_postbuild_validation_stay_distinct():
    original={'passed':False,'failure':{'type':'ValueError','message':'Original guard rejected compatibility fallback'}}
    accepted={'passed':True,'exit_input_authentication_and_original_build_tree_unchanged':True,
              'rebuild_install_pyLM_h5py_or_SSA_executed':False}
    runner.check_build_provenance(original,accepted)
    for before,after in [({**original,'passed':True},accepted),(original,{**accepted,'passed':False}),
                         (original,{**accepted,'exit_input_authentication_and_original_build_tree_unchanged':False})]:
        with pytest.raises(ValueError):runner.check_build_provenance(before,after)


def test_native_recordings_require_complete_source_grid_and_monotone_birth_pools():
    facts=hdf_facts();facts['counts']=facts['counts'][:2];facts['times']=facts['times'][:2]
    with pytest.raises(ValueError):runner.check_hdf5(runner.case_spec('repeat_a'),facts)
    facts=hdf_facts();facts['counts'][50][0]=0
    with pytest.raises(ValueError):runner.check_hdf5(runner.case_spec('repeat_a'),facts)
