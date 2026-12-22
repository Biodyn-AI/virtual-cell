"""Pure preparation controls; never import lm, h5py or pyLM."""
import importlib.util
from pathlib import Path
import pytest

SPEC=importlib.util.spec_from_file_location('pylm_gate_v2',Path(__file__).parents[1]/'scripts/reproduce_lm_pylm_compat_v2.py')


@pytest.fixture
def gate():
    module=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(module);return module


def test_source_api_uses_stochastic_rates_empty_string_birth_and_explicit_parameters(gate):
    class Simulation:
        def __init__(self,volume,name):self.volume=volume;self.name=name;self.parameters={};self.calls=[]
        def defineSpecies(self,names):
            self.species_id=list(names);self.particleMap={name:i+1 for i,name in enumerate(names)};self.initial_counts={name:0 for name in names}
        def addReaction(self,*args):self.calls.append(args)
        def setRandomSeed(self,v):self.parameters['seed']=str(v)
        def setWriteInterval(self,v):self.parameters['writeInterval']=str(v)
        def setHookInterval(self,v):self.parameters['hookInterval']=str(v)
        def setSimulationTime(self,v):self.parameters['maxTime']=str(v)
    simulation=gate.toy_model(type('CME',(),{'CMESimulation':Simulation}))
    assert simulation.volume is None
    assert simulation.calls==[('', 'Clock',10.),('Gate','Product',100.)]
    assert simulation.particleMap=={'Clock':1,'Gate':2,'Product':3,'Scratch':4}
    assert simulation.initial_counts==dict.fromkeys(gate.SPECIES,0)
    assert simulation.parameters=={'seed':'20261117','writeInterval':'0.05','hookInterval':'0.01','maxTime':'5.0','maxSteps':'1000'}


@pytest.mark.parametrize('names',[['Clock','Clock'],['Clock','Gaté'],[''],['Clock',17],[]])
def test_lossy_ascii_and_ambiguous_species_names_are_rejected(gate,names):
    with pytest.raises(ValueError):gate.validate_names(names)


def test_only_registered_mixed_import_orders_are_allowed(gate):
    assert gate.import_order('lm_then_h5py')==['lm','h5py']
    assert gate.import_order('h5py_then_lm')==['h5py','lm']
    with pytest.raises(ValueError):gate.import_order('auto')


def test_observed_cold_import_trace_cannot_silently_start_with_both_loaded(gate):
    gate.check_import_trace([{'module':'lm','lm_loaded':True,'h5py_loaded':False},
                            {'module':'h5py','lm_loaded':True,'h5py_loaded':True}],'lm_then_h5py')
    with pytest.raises(ValueError):
        gate.check_import_trace([{'module':'lm','lm_loaded':True,'h5py_loaded':True},
                                {'module':'h5py','lm_loaded':True,'h5py_loaded':True}],'lm_then_h5py')


def test_source_import_scan_does_not_promote_visualization_only_dependencies(gate):
    source='import lm, h5py\nfrom .LMLogger import *\ntry:\n from tqdm import tqdm\nexcept ImportError:\n pass\ndef plot():\n import IPython, matplotlib, ipywidgets\n'
    assert gate.module_imports(source)==['lm','h5py','.LMLogger','tqdm']


def test_new_gate_does_not_inherit_historical_mutable_test_closures(gate):
    assert 'tests/test_lm_payload_stage.py' not in gate.PROJECT_INPUTS
    assert 'scripts/build_lm_cpu.py' not in gate.PROJECT_INPUTS
    assert 'results/isosplicer_lm_conformance_readback_saved_independent_review_v1.json' in gate.PROJECT_INPUTS


def test_draft_cannot_import_or_create_a_native_file(gate):
    with pytest.raises(ValueError):gate.require_frozen({'status':'DRAFT_ROOT_PEER_REVIEW_REQUIRED','action':'unchanged_pylm_mixed_hdf5_toy'},'same','same')


def test_original_frozen_v1_protocol_cannot_authorize_new_observer(gate):
    plan={'schema':'vhcell.pylm_mixed_hdf5_preparation.v2',
        'status':'FROZEN_ROOT_REVIEWED','action':'unchanged_pylm_mixed_hdf5_toy',
        'native_import_or_file_IO_authorized':True,'orders':gate.ORDERS,
        'species':gate.SPECIES,'volume':None}
    gate.require_frozen(plan,'same','same')
    plan['schema']='vhcell.pylm_mixed_hdf5_preparation.v1'
    with pytest.raises(ValueError):gate.require_frozen(plan,'same','same')


def test_both_real_hdf5_families_and_unchanged_callback_contract_are_required(gate):
    report={'passed':True,'order':'lm_then_h5py','h5py_version':'3.16.0','HDF5_version':'2.0.0',
        'numpy_version':'2.4.6','pyLM_source_verified':True,'volume':None,'replicates':[1],
        'filename':'/private/lm_then_h5py.lm','file':'/private/lm_then_h5py.lm',
        'particle_map':{'Clock':1,'Gate':2,'Product':3,'Scratch':4},
        'actual_import_trace':[{'module':'lm','lm_loaded':True,'h5py_loaded':False},
                               {'module':'h5py','lm_loaded':True,'h5py_loaded':True}],
        'HDF5_families':['h5py_bundled','native_serial'],
        'callback':{'begin_calls':1,'end_calls':1,'error':None}}
    gate.check_engine_report(report,'lm_then_h5py')
    for key,value in [('HDF5_families',['native_serial']),('volume',1e-12),('replicates',[]),
                      ('pyLM_source_verified',False),('filename','/other/file'),('order','h5py_then_lm')]:
        altered=dict(report);altered[key]=value
        with pytest.raises(ValueError):gate.check_engine_report(altered,'lm_then_h5py')


def test_native_callback_and_file_evidence_survives_later_observation_failure(gate, tmp_path):
    filename = tmp_path/'toy.lm';filename.write_bytes(b'saved native file')
    simulation = type('Simulation', (), {'volume': None, 'replicates': [1],
        'filename': str(filename), 'particleMap': {'Clock': 1}})()
    observer = type('Observer', (), {'report': {'begin_calls': 1, 'end_calls': 1, 'end_counts': [55,0,0,0]}})()
    report = {'passed': False, 'order': 'lm_then_h5py', 'actual_import_trace': ['already_observed']}
    checkpoint = tmp_path/'native_completed.json'
    gate.checkpoint_native_completion(report, simulation, observer, filename, checkpoint)
    try:
        raise ValueError('Unknown deleted ELF later')
    except ValueError:
        report['error'] = 'later observation failed'
    retained = gate.read(checkpoint)
    assert report['native_execution_completed'] is True
    assert retained['passed'] is False
    assert retained['callback'] == observer.report
    assert retained['native_file_SHA256'] == gate.digest(filename)
    assert retained['actual_import_trace'] == ['already_observed']
    assert retained['native_file_bytes'] == len(b'saved native file')


def test_hdf5_providers_must_match_registered_bytes_not_only_family_names(gate):
    paths=['/private/native/libhdf5_serial.so.103','/reader/h5py.libs/libhdf5-test.so']
    plan={'reader_import_path':'/reader','actual_runtime_files':{name:{'bytes': 4,'SHA256':'abc'} for name in paths}}
    loaded={name:{'bytes':4,'sha256':'abc'} for name in paths}
    assert gate.verify_hdf5_providers(loaded,plan)==['h5py_bundled','native_serial']
    for changed in [{paths[0]:loaded[paths[0]]},dict(loaded, **{'/other/libhdf5.so':{'bytes':4,'sha256':'abc'}}),
                    dict(loaded, **{paths[1]:{'bytes':4,'sha256':'wrong'}})]:
        with pytest.raises(ValueError):gate.verify_hdf5_providers(changed,plan)
