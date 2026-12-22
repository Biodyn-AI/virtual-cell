"""Manufactured source-worker tests; no native constructor, solver or source data."""
from fractions import Fraction
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import zlib

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
specification = importlib.util.spec_from_file_location('native_dense_worker', ROOT/'scripts/run_native_dusp6_dense_source_v1.py')
worker = importlib.util.module_from_spec(specification)
specification.loader.exec_module(worker)
STAGING_PEAK=0


@pytest.fixture
def tmp_path():
    # Only this test's manufactured files are removed; no shared pytest tree.
    with tempfile.TemporaryDirectory(prefix='vhcell-native-dense-manufactured-') as folder:
        path=Path(folder)
        try:yield path
        finally:
            global STAGING_PEAK
            actual=sum(item.stat().st_size for item in path.rglob('*') if item.is_file())
            STAGING_PEAK=max(STAGING_PEAK,actual)
            assert actual<=32768
    assert not path.exists()


def dense(order=2, start=0., stop=1.):
    return SimpleNamespace(t_old=start, t=stop, order=order,
        t_shift=np.arange(order, dtype=float)*-.25+stop,
        denom=np.arange(1, order+1, dtype=float)*.25,
        D=np.array([[2., 3.]]+[[0., 0.]]*order))


def header():
    return worker.stream_header('no_EGF', 'a'*64, 'b'*64, (2., 4.))


def test_stream_layout_crc_and_bitwise_zero_padding(tmp_path):
    for order in range(1, 6):
        row = worker.pack_record(dense(order))
        assert len(row) == 200
        assert zlib.crc32(row[:196]) & 0xffffffff == struct.unpack('<I', row[196:])[0]
        assert row[17:20] == b'\0'*3
        values = struct.unpack('<ddB3x5d5d12dI', row)
        assert values[:3] == (0., 1., order)
        assert row[20+8*order:60] == b'\0'*(8*(5-order))
        assert row[60+8*order:100] == b'\0'*(8*(5-order))
        assert row[100+16*(order+1):196] == b'\0'*(16*(5-order))
    path = tmp_path/'case.bdf'
    calls = []
    writer = worker.DenseWriter(path, header(), lambda amount: calls.append(amount), {'steps':0})
    writer.append(dense(start=0., stop=1.))
    writer.append(dense(start=1., stop=2.))
    writer.close()
    payload = path.read_bytes()
    assert payload[:8] == b'VHCDBF1\n'
    width = struct.unpack('<I',payload[8:12])[0]
    assert json.loads(payload[12:12+width]) == header()
    assert len(payload) == 12+width+400 and calls
    with pytest.raises(FileExistsError):
        worker.DenseWriter(path, header(), lambda _:None, {'steps':0})


def test_stream_cap_and_gap_fail_without_replacing_preserved_prefix(tmp_path):
    ledger = {'steps':9999}
    writer = worker.DenseWriter(tmp_path/'one.bdf', header(), lambda _:None, ledger)
    writer.append(dense())
    before = (tmp_path/'one.bdf').read_bytes()
    with pytest.raises(ValueError, match='STEP_CAP'):
        writer.append(dense(start=1., stop=2.))
    assert (tmp_path/'one.bdf').read_bytes() == before and ledger['steps'] == 10000
    writer.close()
    writer = worker.DenseWriter(tmp_path/'two.bdf', header(), lambda _:None, {'steps':0})
    writer.append(dense())
    before = (tmp_path/'two.bdf').read_bytes()
    with pytest.raises(ValueError, match='ADJACENCY'):
        writer.append(dense(start=1.1, stop=2.))
    assert (tmp_path/'two.bdf').read_bytes() == before
    writer.close()


def test_quadrature_partition_and_exact_coverage_include_all_grid_boundaries():
    pieces = worker.interval_pieces(0., 4., (0., 1., 2., 4.))
    assert pieces == [(0,0.,1.),(1,1.,2.),(2,2.,4.)]
    assert worker.interval_pieces(1., 2., (0.,1.,2.,4.)) == [(1,1.,2.)]
    for left,right in ((-1.,1.),(0.,5.),(1.,1.)):
        with pytest.raises(ValueError): worker.interval_pieces(left,right,(0.,1.,2.,4.))
    sums = [Fraction()]*3
    for left,right in ((0.,.1),(.1,1.1),(1.1,4.)):
        for index,a,b in worker.interval_pieces(left,right,(0.,1.,2.,4.)):
            sums[index] += Fraction.from_float(b)-Fraction.from_float(a)
    assert sums == [Fraction(1),Fraction(1),Fraction(2)]


def test_literal_arithmetic_preserves_grouping_and_rejects_unknown_nodes():
    tree = ['*',['*',['*',['name','k'],['name','m']],
            ['/', ['name','E'], ['+', ['name','K'],['name','E']]]], ['name','V']]
    values = {'k':.1,'m':.1,'E':.1,'K':.2,'V':1.}
    assert worker.evaluate_expression(tree,values).hex() == (.1*.1*(.1/(.2+.1))*1.).hex()
    with pytest.raises(ValueError): worker.evaluate_expression(['call','exp',['number',1.]],values)
    with pytest.raises(ValueError): worker.evaluate_expression(['name','absent'],values)


def test_native_and_counter_comparison_uses_all1196_and_six_amount_conversions():
    current = np.zeros((10,1204)); old = np.zeros((10,1202));Q=np.zeros((10,922))
    assert worker.compare_v5(current,Q,old,2.)['native'] == 0
    Q[:,-5] = 2e-29
    report = worker.compare_v5(current,Q,old,2.)
    assert report['counters'] == pytest.approx(2e-29/(1e-26+1e-5*2e-29))
    current[:,1195] = 1.
    with pytest.raises(ValueError): worker.compare_v5(current,Q,old,2.)
    with pytest.raises(ValueError): worker.compare_v5(current,Q,old[:,:1201],2.)


def test_bitwise_qprime_witness_rejects_signed_zero_and_every_coordinate():
    first=np.zeros((11,922));second=first.copy()
    worker.require_qprime(first,second)
    second[10,921]=-0.
    with pytest.raises(ValueError): worker.require_qprime(first,second)
    second=first.copy();second[8,811]=1e-300
    with pytest.raises(ValueError): worker.require_qprime(first,second)


def test_array_journal_appends_unique_members_and_preserves_failed_prefix(tmp_path):
    names=[]
    journal=worker.ArrayJournal(tmp_path/'checkpoints.npz',lambda amount:names.append(amount))
    journal.add('no_EGF_times',np.arange(3,dtype=float))
    before=(tmp_path/'checkpoints.npz').read_bytes()
    with pytest.raises(ValueError):journal.add('no_EGF_times',np.zeros(1))
    assert (tmp_path/'checkpoints.npz').read_bytes()==before
    journal.add('no_EGF_solver_coordinates',np.zeros((3,922)))
    with np.load(tmp_path/'checkpoints.npz',allow_pickle=False) as raw:
        assert raw.files==['no_EGF_times','no_EGF_solver_coordinates']
        assert raw['no_EGF_solver_coordinates'].shape==(3,922)
    assert names


def test_aggregation_records_quad_return_before_nonconvergence_rejection():
    totals=np.zeros(9);errors=np.zeros(9);counts=np.zeros(9,dtype=np.uint64)
    coverage=[Fraction() for _ in range(9)]
    def failed_quad(function,a,b,**options):
        assert options == {'epsabs':1e-32,'epsrel':1e-10,'limit':32,'full_output':1}
        return 2.,.25,{'neval':7},'not converged'
    with pytest.raises(ValueError,match='QUADRATURE'):
        worker.integrate_piece(lambda _:1.,0,0.,1.,failed_quad,totals,errors,counts,coverage)
    assert totals[0]==2. and errors[0]==.25 and counts[0]==7
    assert coverage[0]==Fraction(1)


def test_negative_quadrature_value_is_preserved_and_rejected():
    totals=np.zeros(9);errors=np.zeros(9);counts=np.zeros(9,dtype=np.uint64)
    coverage=[Fraction() for _ in range(9)]
    with pytest.raises(ValueError,match='NEGATIVE_QUADRATURE'):
        worker.integrate_piece(lambda _:1.,0,0.,1.,lambda *a,**k:(-1e-300,0.,{'neval':1}),
            totals,errors,counts,coverage)
    assert totals[0]==-1e-300 and counts[0]==1 and coverage[0]==1


def test_record_generated_pyc_is_explicitly_unanchored_and_other_unhashed_files_reject(tmp_path):
    site=tmp_path/'venv/lib/python3.11/site-packages'
    folder=site/'sample-1.dist-info';package=site/'sample'
    folder.mkdir(parents=True);(package/'__pycache__').mkdir(parents=True)
    source=package/'__init__.py';source.write_bytes(b'fixture=1\n')
    cache=package/'__pycache__/__init__.cpython-311.pyc';cache.write_bytes(b'manufactured cache')
    import base64,csv,hashlib
    checksum=base64.urlsafe_b64encode(hashlib.sha256(source.read_bytes()).digest()).decode().rstrip('=')
    rows=[['sample/__init__.py','sha256='+checksum,str(source.stat().st_size)],
          ['sample/__pycache__/__init__.cpython-311.pyc','',''],['sample-1.dist-info/RECORD','','']]
    def write_rows():
        with (folder/'RECORD').open('w',newline='') as handle:csv.writer(handle).writerows(rows)
    write_rows()
    first=worker.record_files(site,folder,'sample')
    assert first['files']==1 and first['generated_unanchored_artifacts']
    cache.write_bytes(b'changed manufactured cache')
    assert worker.record_files(site,folder,'sample')!=first
    (package/'unhashed.txt').write_text('manufactured')
    rows[1]=['sample/unhashed.txt','',''];write_rows()
    with pytest.raises(ValueError,match='UNHASHED_RECORD'):worker.record_files(site,folder,'sample')


def test_public_contract_and_frozen_delta_have_no_actual_source_access(monkeypatch):
    monkeypatch.setattr(worker,'shared_metadata',lambda:{'numpy':{'version':'manufactured'},'scipy':{'version':'manufactured'}})
    profile=worker.profile_contract()
    assert len(worker.PHASE_FILES)==24 and len(set(worker.PHASE_FILES))==24
    assert len(worker.INPUTS)==len(set(worker.INPUTS))
    assert profile['protocol']['maximum_aggregate_accepted_steps']==10000
    assert profile['criteria']['qprime']=='bitwise_scaled922_including_signed_zero'
    plan={**profile,'status':'DRAFT','input_sha256':{name:worker.FIXED_PINS.get(name,'0'*64) for name in worker.INPUTS},'approval_sha256':{}}
    worker.require_plan(plan,frozen=False)
    frozen={**plan,'status':'FROZEN','approval_sha256':{worker.ROOT_REVIEW:'1'*64,worker.PEER_REVIEW:'2'*64}}
    worker.require_plan(frozen,frozen=True)
    changed=json.loads(worker.encoded(frozen));changed['protocol']['quadrature']['limit']=64
    with pytest.raises(ValueError):worker.require_plan(changed,frozen=True)
    changed=json.loads(worker.encoded(frozen));changed['input_sha256'].pop(next(iter(worker.INPUTS)))
    with pytest.raises(ValueError):worker.require_plan(changed,frozen=True)


def test_full_phase_charge_avoids_append_races_without_crediting_unowned_growth():
    first=worker.project_bound(1000,100,200)
    assert worker.project_bound(1000,400100,200)==first
    assert worker.project_bound(1100,400100,200)==first+100
    assert worker.project_bound(1000,4194304,200)==first
    with pytest.raises(ValueError):worker.project_bound(1000,4194304,200,1)


def test_fast_resource_guard_remeasures_owned_caps_and_full_scan_refreshes_maximum(tmp_path,monkeypatch):
    monkeypatch.setattr(worker,'ROOT',tmp_path)
    owned=tmp_path/worker.SELF;owned.parent.mkdir(parents=True);owned.write_bytes(b'a')
    other=tmp_path/'other.bin';other.write_bytes(b'12345')
    policy={'native_dusp6_dense_source_v1_scope':{'maximum_complete_bytes':4194304},
        'open_phases':{worker.PHASE:{'remaining_bytes':4194304},'other':{'remaining_bytes':100}},
        'reserved_future_output_bytes':0,'new_private_caches':{},
        'maximum_project_path_visible_bytes':10**9,'minimum_filesystem_free_bytes':1}
    monkeypatch.setattr(worker,'read',lambda _:policy)
    monkeypatch.setattr(worker,'resource_probe',lambda:{'free':10**12,'memory':8*1024**3,'cpu':0.,'rss':1024})
    original=Path.rglob;calls=[]
    def counted(path,pattern):calls.append(pattern);return original(path,pattern)
    monkeypatch.setattr(Path,'rglob',counted)
    baseline={};first=worker.resources({},baseline=baseline)
    assert calls==['*']
    owned.write_bytes(b'a'*40)
    fast=worker.resources({},baseline=baseline,scan=False)
    assert calls==['*'] and fast['phase_bytes']==40
    assert fast['project_upper_bound']==first['project_upper_bound']
    other.write_bytes(b'123456')
    refreshed=worker.resources({},baseline=baseline)
    assert len(calls)==2 and refreshed['project_upper_bound']==first['project_upper_bound']+1
    other.write_bytes(b'1')
    assert worker.resources({},baseline=baseline)['project_upper_bound']==refreshed['project_upper_bound']
    with pytest.raises(ValueError):worker.resources({},extra=4194304,baseline=baseline,scan=False)
    monkeypatch.setattr(worker,'phase_inventory',lambda:{worker.SELF:98305})
    with pytest.raises(ValueError):worker.resources({},baseline=baseline,scan=False)


def test_short_stream_write_keeps_prefix_but_cannot_increment_accepted_ledger(tmp_path):
    writer=worker.DenseWriter(tmp_path/'short.bdf',header(),lambda _:None,{'steps':0})
    handle=writer.handle
    class Short:
        def write(self,body):return handle.write(body[:17])
        def flush(self):return handle.flush()
        def fileno(self):return handle.fileno()
        def close(self):return handle.close()
    writer.handle=Short()
    with pytest.raises(ValueError,match='SHORT_WRITE'):writer.append(dense())
    writer.close()
    assert writer.ledger['steps']==0
    payload=(tmp_path/'short.bdf').read_bytes()
    assert len(payload)==12+len(worker.encoded(header()))+17


class MemoryJournal:
    def __init__(self):self.arrays={}
    def add(self,name,array):
        assert name not in self.arrays
        self.arrays[name]=np.asarray(array).copy()


def fake_bundle():
    keep=tuple([*range(914),*range(1196,1204)])
    scales=np.ones(1204);scales[-8:]=1e-9
    C0=np.zeros(1204);C0[:2]=1.
    selected=scales[list(keep)]
    def reconstruct(time,values):
        full=np.zeros(1204);full[list(keep)]=values
        return full
    class Observer:
        species=tuple('s'+str(i) for i in range(1204))
        volume_litre=1.
        def __call__(self,time,C):
            derivative=np.zeros(1204);derivative[-8:]=.5
            return derivative
    observer=Observer()
    class Amounts:
        initial_state=(C0*scales)[list(keep)]
        def __call__(self,time,Q):
            return (observer(time,reconstruct(time,Q/selected))*scales)[list(keep)]
    entry=dict(constructor_C0=C0,scales=scales,solver_Q0=C0*scales,entry_C0=C0.copy())
    return SimpleNamespace(entry=entry,observer=observer,full_map=SimpleNamespace(scales=scales),
        native=SimpleNamespace(kept_indices=keep,reconstruct=reconstruct),
        coordinates=SimpleNamespace(scales=selected,decode=lambda Q:Q/selected),
        amounts=Amounts(),projection=(0,1),qconstants={'kappa':1.,'Km':1.,'source_volume':1.,
            'concentration_unit':'nM','clock_unit':'source_second','provenance':'manufactured'},
        expressions=[['number',.5]]*8,literal_constants={},absolute=np.ones(922)*1e-12,
        jac=lambda t,Q:None)


def fake_runtime(fail=False):
    # Import only the approved pure manufactured evaluator; no native imports.
    pure_spec=importlib.util.spec_from_file_location('manufactured_source_forcing',ROOT/'src/vhcell/projected_birth_forcing.py')
    pure=importlib.util.module_from_spec(pure_spec);sys.modules[pure_spec.name]=pure;pure_spec.loader.exec_module(pure)
    class BDF:
        def __init__(self,fun,t0,y0,tstop,**settings):
            self.t=t0;self.t_old=t0;self.y=y0.copy();self.start=y0.copy()
            self.derivative=fun(t0,y0);self.status='running';self.nfev=1;self.njev=0;self.nlu=0
        def step(self):
            self.t_old=self.t;self.t=86400.;self.y=self.start+self.t*self.derivative
            if fail:self.y[0]=-1.
            self.status='finished'
        def dense_output(self):
            outer=self
            class Dense:
                t_old=0.;t=86400.;order=1
                t_shift=np.array([86400.]);denom=np.array([86400.])
                D=np.stack([outer.y,outer.derivative*86400.])
                def __call__(self,t):return outer.start+t*outer.derivative
            return Dense()
    def quad(function,a,b,**settings):return function((a+b)/2)*(b-a),0.,{'neval':1}
    return SimpleNamespace(BDF=BDF,quad=quad,DenseStep=pure.DenseStep,
        PiecewiseProjection=pure.PiecewiseProjection,native_birth_rate=pure.native_birth_rate)


def test_four_fake_sources_preserve_exact64_members_allpoints_and_canonical_amounts(tmp_path):
    runtime=fake_runtime();ledger={'steps':0};journal=MemoryJournal();traces={}
    for case in worker.CASES:
        bundle=fake_bundle();record={}
        writer=worker.DenseWriter(tmp_path/(case+'.bdf'),header(),lambda _:None,ledger)
        trace=worker.run_case(runtime,bundle,case,writer,journal,ledger,record,lambda:None)
        assert record['completed'] and record['quadrature_complete']
        assert record['point_check']['points']==11
        assert trace.Q.shape==(10,922) and trace.full.shape==(10,1204)
        assert np.array_equal(journal.arrays[case+'_last_solver_coordinates'],trace.Q[-1])
        assert journal.arrays[case+'_point_direct_qprime'].tobytes()==journal.arrays[case+'_point_reduced_qprime'].tobytes()
        assert record['coverage_source_seconds']==[str(Fraction(int(b-a))) for a,b in zip(worker.TIMES,worker.TIMES[1:])]
        assert worker.compare_v5(trace.full,trace.Q,trace.full[:,:1202],1.)['native']==0
        traces[case]=trace
    assert ledger['steps']==4 and len(journal.arrays)==64
    assert set(journal.arrays)=={case+'_'+field for case in worker.CASES for field in worker.CHECKPOINT_FIELDS}
    for prefix in ('no_EGF','EGF_1nM'):
        assert worker.compare_pair(runtime,traces[prefix],traces[prefix+'_tight'])['projected_q_diagnostic']==0
    assert worker.raw_forecast()<=3670016


def test_negative_dense_interval_is_preserved_before_rejection_and_laststate_saved(tmp_path):
    journal=MemoryJournal();record={};ledger={'steps':0};path=tmp_path/'failed.bdf'
    writer=worker.DenseWriter(path,header(),lambda _:None,ledger)
    with pytest.raises(ValueError,match='DENSE_SIGN_REJECTED'):
        worker.run_case(fake_runtime(fail=True),fake_bundle(),'no_EGF',writer,journal,ledger,record,lambda:None)
    assert ledger['steps']==1 and path.stat().st_size>200
    assert not record['completed'] and not record['quadrature_complete']
    assert journal.arrays['no_EGF_last_solver_coordinates'][0]==-1.
    assert journal.arrays['no_EGF_solver_coordinates'].shape==(10,922)
    assert journal.arrays['no_EGF_quadrature_amounts'].tolist()==[0.]*9


def test_last_exposed_state_uses_original_solver_tolerances_not_exact_endpoint_equality(tmp_path):
    rejected=[];records={}
    for kind in ('nan','bad','ulp'):
        runtime=fake_runtime();base=runtime.BDF
        class Endpoint(base):
            def step(self):
                super().step()
                if kind=='nan':self.y[800]=float('nan')
                elif kind=='bad':self.y[800]=1.
                else:self.y[0]=np.nextafter(self.y[0],np.inf)
        runtime.BDF=Endpoint
        record={};records[kind]=record;ledger={'steps':0};journal=MemoryJournal()
        writer=worker.DenseWriter(tmp_path/(kind+'.bdf'),header(),lambda _:None,ledger)
        try:worker.run_case(runtime,fake_bundle(),'no_EGF',writer,journal,ledger,record,lambda:None)
        except ValueError as error:
            assert 'LAST_SOLVER_STATE' in str(error)
            rejected.append(kind)
        assert journal.arrays['no_EGF_last_solver_coordinates'].shape==(922,)
    assert rejected==['nan','bad']
    assert records['ulp']['completed'] and 0<records['ulp']['last_state_error']<=1


def test_stream_close_failure_still_preserves_exposed_checkpoint_and_laststate_arrays(tmp_path):
    journal=MemoryJournal();record={};ledger={'steps':0}
    writer=worker.DenseWriter(tmp_path/'close.bdf',header(),lambda _:None,ledger)
    close=writer.close
    def failing_close():close();raise OSError('manufactured_close_failure')
    writer.close=failing_close
    with pytest.raises(OSError,match='manufactured_close_failure'):
        worker.run_case(fake_runtime(),fake_bundle(),'no_EGF',writer,journal,ledger,record,lambda:None)
    assert journal.arrays['no_EGF_last_solver_coordinates'].shape==(922,)
    assert journal.arrays['no_EGF_solver_coordinates'].shape==(10,922)
    assert not record['completed'] and record['finalization_failures']


def test_result_cap_retains_original_failure_and_never_publishes_true():
    original={'schema':'native_dusp6_dense_source_result_v1','passed':True,
        'failure':{'type':'Manufactured','message':'earlier'},'large':'x'*70000}
    published=json.loads(worker.bounded_result(original))
    assert published['passed'] is False and published['failure']['message']=='RESULT_CAP'
    assert published['pre_publication_failure']==original['failure']
    assert published['candidate_bytes']==len(worker.encoded(original))


@pytest.mark.parametrize('after_one',[False,True])
def test_failed_bdf_step_does_not_reemit_stale_dense_basis(tmp_path,after_one):
    runtime=fake_runtime();base=runtime.BDF
    class Failed(base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);self.t_old=None;self.calls=0
        def step(self):
            self.calls+=1
            if after_one and self.calls==1:
                super().step();self.status='running';return None
            self.status='failed';return 'manufactured_failed_step'
    runtime.BDF=Failed
    ledger={'steps':0};record={};journal=MemoryJournal()
    writer=worker.DenseWriter(tmp_path/'failure.bdf',header(),lambda _:None,ledger)
    with pytest.raises(ValueError,match='NATIVE_BDF_FAILURE:manufactured_failed_step'):
        worker.run_case(runtime,fake_bundle(),'no_EGF',writer,journal,ledger,record,lambda:None)
    assert ledger['steps']==int(after_one)
    assert journal.arrays['no_EGF_last_solver_time'].tolist()==([86400.] if after_one else [0.])
    assert journal.arrays['no_EGF_last_solver_coordinates'].shape==(922,)


@pytest.mark.parametrize('mutate',[False,True])
def test_fake_main_preserves_primary_failure_and_still_runs_final_checks(tmp_path,monkeypatch,mutate):
    source=tmp_path/worker.SOURCE;source.parent.mkdir(parents=True);source.write_text('manufactured only')
    cache=tmp_path/'old';cache.mkdir()
    (cache/'species.json').write_text(json.dumps({'shape':[10,1202],'times':list(worker.TIMES),'species':[]}))
    plan={'metadata_contract_sha256':'a'*64,'input_sha256':{},'approval_sha256':{},'status':'FROZEN'}
    calls={'auth':0,'library':0,'old':0,'resource':0}
    monkeypatch.setattr(worker,'ROOT',tmp_path);monkeypatch.setattr(worker,'OLD_CACHE',cache)
    monkeypatch.setattr(worker,'read',lambda name:plan if name==worker.FINAL else {'source_sha256':worker.FIXED_PINS[worker.SOURCE]})
    monkeypatch.setattr(worker,'require_plan',lambda *a,**k:None)
    monkeypatch.setattr(worker,'verify_approvals',lambda *a,**k:None)
    monkeypatch.setattr(worker.resource,'setrlimit',lambda *a:None)
    def authenticate(*a,**k):
        calls['auth']+=1
        if mutate and calls['auth']>2:raise ValueError('manufactured_pin_mutation')
    monkeypatch.setattr(worker,'authenticate',authenticate)
    def resources(*a,**k):calls['resource']+=1;return {'manufactured':True}
    monkeypatch.setattr(worker,'resources',resources)
    def libraries():calls['library']+=1;return {'manufactured':'same'}
    monkeypatch.setattr(worker,'verify_libraries',libraries)
    def old():calls['old']+=1;return {'manufactured':'same'}
    monkeypatch.setattr(worker,'old_cache_snapshot',old)
    runtime=SimpleNamespace(origins={'manufactured':'same'},np=None,scipy=None,libsbml=None,roadrunner=None)
    monkeypatch.setattr(worker,'load_runtime',lambda:runtime)
    monkeypatch.setattr(worker,'module_origins',lambda *a:runtime.origins)
    def bundle(*a):raise RuntimeError('manufactured_stage_failure')
    monkeypatch.setattr(worker,'make_bundle',bundle)
    (tmp_path/'results').mkdir();(tmp_path/'runs').mkdir()
    assert worker.main('p'*64,'r'*64)==1
    report=json.loads((tmp_path/worker.RESULT).read_bytes())
    assert report['passed'] is False
    assert report['failure']['message']=='manufactured_stage_failure'
    assert calls['resource']>=2 and calls['auth']>=2
    if mutate:assert report['final_check_failure']['message']=='manufactured_pin_mutation'
    else:
        assert report['all_pins_unchanged_after'] and report['old_cache_unchanged_after']
        assert calls['library']==2 and calls['old']==2
    assert report['raw_absent'] and worker.METADATA in report['raw_artifacts']


def test_manufactured_staging_peak_is_bounded_and_scoped():
    assert STAGING_PEAK<=32768
    print('manufactured_staging_peak_bytes',STAGING_PEAK)
