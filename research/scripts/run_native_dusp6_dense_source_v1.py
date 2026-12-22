"""Fresh native source projection; actual execution requires frozen root gates."""
import base64
import csv
from fractions import Fraction
import hashlib
import importlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import resource
import runpy
import shutil
import signal
import stat
import struct
import sys
import time
from types import SimpleNamespace
import warnings
import zipfile
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PHASE = 'native_dusp6_dense_source_v1'
SELF = 'scripts/run_native_dusp6_dense_source_v1.py'
AUTHOR_FILES = (SELF,'tests/test_native_dusp6_dense_source_v1.py','docs/NATIVE_DUSP6_DENSE_SOURCE_V1_PLAN.md')
ROOT_PRODUCER = 'code_history/review_native_dusp6_dense_source_root_v1.py'
SAVED_PRODUCER = 'code_history/review_native_dusp6_dense_source_saved_v1.py'
SAVED_TEST = 'tests/test_native_dusp6_dense_source_saved_v1.py'
MONITOR = 'code_history/monitor_native_dusp6_dense_source_v1.py'
DRAFT = 'models/native_dusp6_dense_source_draft_v1.json'
FINAL = 'models/native_dusp6_dense_source_v1.json'
ROOT_REVIEW = 'results/native_dusp6_dense_source_root_review_v1.json'
PEER_REVIEW = 'results/native_dusp6_dense_source_prelaunch_review_v1.json'
RESULT = 'results/native_dusp6_dense_source_v1.json'
SAVED_REVIEW = 'results/native_dusp6_dense_source_saved_review_v1.json'
FINDINGS = 'docs/NATIVE_DUSP6_DENSE_SOURCE_V1_FINDINGS.md'
CLOSURE = 'results/native_dusp6_dense_source_preservation_v1.json'
LAUNCH = 'runs/native_dusp6_dense_source_v1_launch.json'
LOG = 'runs/native_dusp6_dense_source_v1.log'
EXIT = 'runs/native_dusp6_dense_source_v1_exit.json'
RUN = 'runs/native_dusp6_dense_source_v1'
CASES = ('no_EGF','no_EGF_tight','EGF_1nM','EGF_1nM_tight')
TIMES = (0.,360.,720.,1800.,3600.,7200.,14400.,28800.,57600.,86400.)
STREAMS = tuple(RUN+'/'+case+'.bdf' for case in CASES)
CHECKPOINTS, METADATA = RUN+'/checkpoints.npz', RUN+'/metadata.json'
RAW_FILES = (*STREAMS,CHECKPOINTS,METADATA)
PHASE_FILES = (*AUTHOR_FILES,ROOT_PRODUCER,SAVED_PRODUCER,SAVED_TEST,MONITOR,DRAFT,FINAL,
    ROOT_REVIEW,PEER_REVIEW,RESULT,SAVED_REVIEW,FINDINGS,CLOSURE,LAUNCH,LOG,EXIT,*RAW_FILES)
POLICY = 'results/resource_budget_phase_v120.json'
SOURCE = 'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
REGISTRY = 'results/source_invariant_registry_v1.json'
V5_PLAN = 'models/three_gene_expression_v5.json'
V5_SUMMARY = 'runs/three_gene_expression_v5/summary.json'
V5_REVIEW = 'results/three_gene_expression_saved_review_v5.json'
V5_CLOSURE = 'results/three_gene_expression_v5_preservation.json'
OLD_CACHE = Path('/home/ubuntu/.cache/vhcell-expression-full-v5')
ENVIRONMENT = 'results/ampk_cpu_runtime_metadata_v2.json'
OVERLAY = 'results/ampk_cpu_runtime_solver_overlay_v1.json'
RR_ENVIRONMENT = 'models/upr_engineering_v2.json'
FORCING = 'src/vhcell/projected_birth_forcing.py'
EVENTS = (('PTEN_RNA','vTC102','m_PTEN'),('PTEN_protein','vTL102','PTEN'),
    ('DUSP6_RNA','vTC92','m_DUSP6'),('DUSP6_protein','vTL92','MKP3'),
    ('SPRY2_RNA','vTC68','m_SPRY2'),('SPRY2_protein','vTL68','Sp'),
    ('PIK3C2A_RNA','vTC81','m_PIK3C2A'),('PIK3C2A_protein','vTL81','PI3K2'))
LIMITS = {'CPU_seconds':600,'work_wall_seconds':900,'whole_wall_seconds':930,'RSS_bytes':2684354560,
    'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944,'CPU_affinity':[0],'core_limit':0}
PROTOCOL = {'cases':list(CASES),'times_source_seconds':list(TIMES),'native':1196,'promoters':282,
    'retained_native':914,'counters':8,'solver':922,'full':1204,'old_full':1202,'native_BDF_solves':4,
    'rtol_standard':1e-7,'rtol_tight':1e-9,'native_atol_nM':1e-12,'SPRY2_atol_nM':1e-18,
    'maximum_aggregate_accepted_steps':10000,'record_format':'<ddB3x5d5d12dI','record_bytes':200,
    'header_maximum_bytes':1024,'knot_owner':'right','certificate_max_depth':12,'certificate_max_nodes':4096,
    'quadrature':{'epsabs':1e-32,'epsrel':1e-10,'limit':32},
    'resource_guards':{'full_nonphase_scan':'prelaunch,before/after each case,final publication',
        'per_step_append':'fresh owned caps/free/RAM/RSS/CPU with explicit nondecreasing baseline',
        'other_project_writers_and_inputs':'held immutable during actual',
        'external_monitor':'fresh global nonphase scan every live probe'},
    'certificate_digest_framing':'canonical compact sorted UTF8 JSON plus LF per accepted record',
    'point_order':['Centry',*['returned_'+str(i) for i in range(10)]],
    'quad_retention':'value/error/neval aggregates and exact coverage; adaptive internal arrays not retained'}
CRITERIA = {'native_absolute_nM':1e-6,'native_relative':.005,'counter_absolute_mol':1e-26,
    'counter_relative':1e-5,'counter_value_floor_mol':-1e-28,'counter_increment_floor_mol':-1e-28,
    'last_state':'source_solver_tolerance_scaled_endpoint',
    'native_floor_nM':-1e-9,'rate_absolute_mol_per_source_second':1e-40,
    'rate_relative':1e-12,'projection_absolute_mol':1e-40,'projection_relative':1e-12,
    'qprime':'bitwise_scaled922_including_signed_zero','q_pair_absolute_mol_per_source_second':1e-26/86400,
    'q_pair_relative':1e-5,'continuous_global_error_bound_claimed':False}
RAW_BOUNDS = {'maximum_bytes':3670016,'metadata_bytes':65536,'complete_NPZ_members':64,
    'NPY_member_bytes':131072,'NPZ_expanded_bytes':2097152,'stream_record_bytes':200,
    'stream_headers_total':4096,'maximum_aggregate_records':10000}
CHECKPOINT_FIELDS = ('constructor_C0','coordinate_scales','solver_Q0','entry_C0','times',
    'solver_coordinates','full_concentrations','point_birth_rates','literal_birth_rates',
    'point_direct_qprime','point_reduced_qprime','quadrature_amounts','quadrature_errors',
    'quadrature_evaluations','last_solver_time','last_solver_coordinates')
FIXED_PINS = {
    POLICY:'cfc5ba528a47946b9a77f28b3ac8d3b1d10c791820e8c4944c9fa638d23af7d8',
    SOURCE:'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c',
    'src/vhcell/__init__.py':'93c4b2327038a02172fa979c295876e569b4768899f899f4a4c99a8db99b8c6e',
    'src/vhcell/analytic_source_binding.py':'989dec937b7be246fe2bc491c2ba72b9389ac774055765274574f77c2c72675e',
    'src/vhcell/analytic_promoters.py':'eb80096ea4872d29cbe3a2017647a65d72961ae622d851fcb40a6ac450f9fdcd',
    'src/vhcell/expression_events.py':'d40389528283d59fc6b26e97e68577e3de348a4f795bd0169f42598454ee9807',
    'src/vhcell/expression_amounts.py':'b6d22752d3faaf66cfcef2baeadf5ce5fcc8bc22c6493c1ce65d5a27b9205847',
    'src/vhcell/signaling_sparse.py':'260ad71a71a8a694dbffaa8b360ccac2cdc8de40fb1c0f1c8f3bac9b777c4162',
    'src/vhcell/signaling.py':'7f0345adc19c93223b70a754b1ad32b6a11ae94d2dd5f8c2f0a7459d71fb7710',
    'src/vhcell/spry2_integration.py':'d2e5d34c50f8bb00cf42ee3c2ce2c78859ad94531cbe9af6c5274b1bf460c536',
    FORCING:'019477f18eb20b6ca8ce1025f23cad06ec326cafb5fd408cf9b29fef6ff69afb',
    'code_history/review_projected_birth_forcing_v1.py':'41e3aa857c4c10e5e653f180bb362618c2ee319ee6e24cf544421502ab2aba23',
    'requirements.lock.txt':'094803b638d67ff6f87d61eaf86d5785fd2d35d2582f1fbd7aa300145a355f14',
    'scripts/run_python.py':'a312ad7d1c7007674ed77b3566881ad4ece5d87fc52a43ceec45ea78bc037372',
    'scripts/supervise_lm_payloads.py':'2aea1271da05b53ce41f650bdd119052041448466da5b7238a1488868e96009d',
    REGISTRY:'8400f1c4f5a5bb6c2ff5d5156c0a5311f7d6c482e264269e26404398b2886327',
    V5_PLAN:'0e639dadff095566990e9439e90cb2baf5b3ec023556e74ad3138d3ddd51be44',
    V5_SUMMARY:'d90aa18d82a135014dd8f78224dd0d97f5579ed8adfcf9278f03e637b336b92a',
    V5_REVIEW:'7f954c6e6e23df22e3ce9b08ba2fcd397643502252422c0af66c6d7d352cf628',
    V5_CLOSURE:'c8317d9c0759ada517716c7bf25615c10a22153d4cf3c835ab9303b4ec97b48a',
    'models/analytic_source_binding_v1.json':'d80adde5bc1533fc62fb3c4ce9091cca42a275d490670f53f07927b35ff16975',
    'runs/analytic_source_binding_v1/summary.json':'0436cc88ab788a3b729690933a4d1c36418fb3bd34dde04768236d92eec32260',
    'results/analytic_source_binding_saved_review_v1.json':'af81e47d553a3fb6c4b955fa0073f78282da833b08af3f6a7a09cf63c9245495',
    'results/analytic_source_binding_preservation_v1.json':'c16f602b540bd4f40956f18058d7caa191b18e77be045164fc35fa278226cbd5',
    ENVIRONMENT:'f33af6b28dff43ad82930053eeed04459180a6ecd7216f9857a2f54ace176e67',
    OVERLAY:'7863f5cbe721811bcbbf10f981acb7f3a2b774cc0f60de52529b75726208ff9c',
    RR_ENVIRONMENT:'64c4e014b70f18719330bc5e29e06bb6ff738eaf669538949fa39cc19d0475a1',
    ROOT_PRODUCER:'d591f7172c02e42a823598d0ed197b3d86dcb04b87e5662ba6d724852915af5b',
    MONITOR:'6b30cfeb2b46f1898d36c9b1d66879b7d6889a15b03da3ab87a1cbf9160e5c8b'}
INPUTS = (*FIXED_PINS,*AUTHOR_FILES,SAVED_PRODUCER,SAVED_TEST)


def need(condition, code):
    if not condition: raise ValueError(code)


def encoded(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')


def digest(path):
    checksum=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):checksum.update(block)
    return checksum.hexdigest()


def read(name):
    return json.loads((ROOT/name).read_bytes())


def public_identity(name,checksum):
    path=ROOT/name
    need(not path.is_symlink() and path.is_file() and digest(path)==checksum,'INPUT_PIN:'+name)


def stream_header(case,protocol_sha,metadata_sha,coordinate_scales):
    need(case in CASES and len(coordinate_scales)==2,'STREAM_CONTEXT')
    return {'schema':'native_dusp6_dense_stream_v1','case':case,'protocol_sha256':protocol_sha,
        'metadata_contract_sha256':metadata_sha,'coordinates':['m_DUSP6','EIF4E'],
        'coordinate_scales':list(coordinate_scales),'amount_basis':'retained_native_amount_coordinates',
        'concentration_unit':'nM','clock_unit':'source_second','provenance':PHASE+'/'+case,
        'record_format':PROTOCOL['record_format'],'record_bytes':200,'t_start':0.,'t_stop':86400.}


def pack_record(dense):
    order=int(dense.order)
    need(type(dense.order) in (int,np.int64,np.int32) and 1<=order<=5,'DENSE_ORDER')
    shifts=np.asarray(dense.t_shift);denom=np.asarray(dense.denom);values=np.asarray(dense.D)
    need(shifts.shape==(order,) and denom.shape==(order,) and values.shape==(order+1,2),'DENSE_SHAPES')
    need(all(a.dtype==np.dtype('float64') and np.isfinite(a).all() for a in (shifts,denom,values))
        and np.all(denom>0) and math.isfinite(dense.t_old) and math.isfinite(dense.t) and dense.t_old<dense.t,'DENSE_DOMAIN')
    padded_shifts=np.zeros(5);padded_denom=np.zeros(5);padded_D=np.zeros((6,2))
    padded_shifts[:order]=shifts;padded_denom[:order]=denom;padded_D[:order+1]=values
    prefix=struct.pack('<ddB3x5d5d12d',dense.t_old,dense.t,order,*padded_shifts,*padded_denom,*padded_D.ravel())
    return prefix+struct.pack('<I',zlib.crc32(prefix)&0xffffffff)


class DenseWriter:
    """Append/fsync complete records before any sign certificate or numerical gate."""
    def __init__(self,path,header,guard,ledger):
        self.path,self.guard,self.ledger,self.last=Path(path),guard,ledger,None
        body=encoded(header);prefix=b'VHCDBF1\n'+struct.pack('<I',len(body))+body
        need(len(prefix)<=1024,'HEADER_CAP');guard(len(prefix))
        self.handle=os.fdopen(os.open(self.path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),'wb')
        try:
            self._write(prefix)
        except Exception:
            self.handle.close();raise

    def _write(self,body):
        written=self.handle.write(body);self.handle.flush();os.fsync(self.handle.fileno())
        need(written==len(body),'STREAM_SHORT_WRITE')

    def append(self,dense):
        need(self.ledger['steps']<10000,'AGGREGATE_STEP_CAP')
        need(self.last is None or self.last==dense.t_old,'DENSE_ADJACENCY')
        body=pack_record(dense);self.guard(len(body))
        self._write(body)
        self.last=float(dense.t);self.ledger['steps']+=1

    def close(self):
        self.handle.close()


class ArrayJournal:
    """One NPZ, unique append-only local members; no temporary replacement copy."""
    def __init__(self,path,guard):
        self.path,self.guard,self.names=Path(path),guard,set()
        need(not self.path.exists(),'FRESH_ARRAY_JOURNAL')

    def add(self,name,array):
        need(name not in self.names and '/' not in name,'UNIQUE_ARRAY_MEMBER')
        values=np.asarray(array);need(not values.dtype.hasobject,'NO_OBJECT_ARRAY')
        buffer=io.BytesIO();np.lib.format.write_array(buffer,values,allow_pickle=False)
        body=buffer.getvalue();need(len(body)<=131072,'NPY_CAP')
        # Central directory rewrites occur inside the same file. Bound its growth
        # conservatively; every completed add closes the ZIP and fsyncs it.
        self.guard(len(body)+1024+128*(len(self.names)+1))
        with zipfile.ZipFile(self.path,'a',compression=zipfile.ZIP_STORED,allowZip64=False) as archive:
            archive.writestr(name+'.npy',body)
        with self.path.open('rb') as handle:os.fsync(handle.fileno())
        os.chmod(self.path,0o600);self.names.add(name)


def interval_pieces(left,right,times=TIMES):
    need(math.isfinite(left) and math.isfinite(right) and times[0]<=left<right<=times[-1],'QUADRATURE_INTERVAL')
    edges=[left,*[t for t in times if left<t<right],right]
    pieces=[]
    for a,b in zip(edges,edges[1:]):
        index=next(i for i in range(len(times)-1) if times[i]<=a<times[i+1])
        pieces.append((index,float(a),float(b)))
    return pieces


def integrate_piece(function,index,left,right,quad,totals,errors,counts,coverage):
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter('always')
        outcome=quad(function,left,right,**PROTOCOL['quadrature'],full_output=1)
    need(type(outcome) in (tuple,list) and len(outcome)>=3,'QUADRATURE_RETURN')
    value,error,info=outcome[:3]
    need(np.isfinite(value) and np.isfinite(error) and error>=0 and type(info.get('neval')) is int
        and info['neval']>=0,'QUADRATURE_RETURN_DOMAIN')
    # These exposed scalars enter durable final aggregates even on nonconvergence.
    totals[index]+=value;errors[index]+=error;counts[index]+=info['neval']
    coverage[index]+=Fraction.from_float(right)-Fraction.from_float(left)
    need(value>=0,'NEGATIVE_QUADRATURE_VALUE')
    need(not notices and len(outcome)==3,'QUADRATURE_NONCONVERGENCE')


def evaluate_expression(tree,values):
    kind=tree[0]
    if kind=='number':answer=float(tree[1])
    elif kind=='name':
        need(tree[1] in values,'LITERAL_UNKNOWN_NAME');answer=float(values[tree[1]])
    else:
        need(kind in ('+','-','*','/','^') and len(tree)>=2,'LITERAL_NODE')
        arguments=[evaluate_expression(child,values) for child in tree[1:]]
        answer=arguments[0]
        if kind=='-' and len(arguments)==1:answer=-answer
        else:
            for following in arguments[1:]:
                if kind=='+':answer+=following
                elif kind=='-':answer-=following
                elif kind=='*':answer*=following
                elif kind=='/':answer/=following
                else:answer=answer**following
    need(math.isfinite(answer),'LITERAL_NONFINITE')
    return answer


def scaled_error(first,second,absolute,relative):
    a,b=np.asarray(first),np.asarray(second)
    need(a.shape==b.shape and a.size and np.isfinite(a).all() and np.isfinite(b).all(),'FINITE_COMPARISON')
    return float(np.max(abs(a-b)/(absolute+relative*np.maximum(abs(a),abs(b)))))


def compare_v5(current,solverQ,old,volume):
    a,q,b=np.asarray(current),np.asarray(solverQ),np.asarray(old)
    need(a.shape==(10,1204) and q.shape==(10,922) and b.shape==(10,1202)
        and math.isfinite(volume) and volume>0,'V5_LAYOUT')
    report={'native':scaled_error(a[:,:1196],b[:,:1196],1e-6,.005),
        'counters':scaled_error(q[:,-8:-2],b[:,1196:1202]*volume*1e-9,1e-26,1e-5)}
    need(max(report.values())<=1,'V5_FULL_COMPARISON')
    return report


def require_qprime(direct,reduced):
    a,b=np.asarray(direct),np.asarray(reduced)
    need(a.shape==b.shape==(11,922) and a.dtype==b.dtype==np.dtype('float64')
        and np.isfinite(a).all() and np.isfinite(b).all()
        and np.array_equal(a.view(np.uint64),b.view(np.uint64)),'QPRIME_BITWISE922')


def shared_metadata():
    packages=read(ENVIRONMENT)['packages']
    return {name:packages[name] for name in ('numpy','scipy')}


def contracts():
    return {'schema':'native_dusp6_dense_source_metadata_contract_v1','protocol':PROTOCOL,'criteria':CRITERIA,
        'limits':LIMITS,'raw_bounds':RAW_BOUNDS,'events':[list(event) for event in EVENTS],
        'checkpoint_fields':list(CHECKPOINT_FIELDS),'checkpoint_shapes':{key:list(value) for key,value in checkpoint_shapes().items()},
        'checkpoint_dtypes':{key:('<u8' if key=='quadrature_evaluations' else '<f8') for key in CHECKPOINT_FIELDS},
        'phase_files':list(PHASE_FILES),
        'source':SOURCE,'registry':REGISTRY,'old_cache':str(OLD_CACHE),
        'source_clock_physical_calibration':False,'new_metabolic_or_LP_solves':0,'new_HTTP_calls':0,
        'continuously_coupled_biological_completion_claimed':False}


def profile_contract():
    metadata=contracts()
    return {**metadata,'schema':'native_dusp6_dense_source_plan_v1','phase':PHASE,
        'metadata_contract_sha256':hashlib.sha256(encoded(metadata)).hexdigest(),
        'read_only_reuse':shared_metadata(),'maximum_code_bytes':4194304,'maximum_raw_bytes':3670016,
        'raw_complete_forecast_bytes':raw_forecast()}


def require_plan(plan,frozen=True):
    need(plan.get('status')==('FROZEN' if frozen else 'DRAFT'),'PLAN_STATUS')
    need(all(encoded(plan.get(key))==encoded(value) for key,value in profile_contract().items()),'PROFILE_CONTRACT')
    need(set(plan.get('input_sha256',{}))==set(INPUTS),'PLAN_INPUT_SET')
    need(all(plan['input_sha256'].get(name)==value for name,value in FIXED_PINS.items()),'FIXED_PINS')
    need(set(plan.get('approval_sha256',{}))==({ROOT_REVIEW,PEER_REVIEW} if frozen else set()),'PLAN_APPROVAL_SET')


def verify_approvals(plan,plan_sha,peer_sha):
    need(digest(ROOT/FINAL)==plan_sha and plan['approval_sha256'][PEER_REVIEW]==peer_sha,'FINAL_PROTOCOL_PEER')
    for name,checksum in plan['approval_sha256'].items():public_identity(name,checksum)
    peer,root,draft=read(PEER_REVIEW),read(ROOT_REVIEW),read(DRAFT)
    draft_sha=digest(ROOT/DRAFT)
    need(peer['passed'] is root['passed'] is True and peer['draft_sha256']==root['draft_sha256']==draft_sha
        and peer['metadata_contract_sha256']==root['metadata_contract_sha256']==plan['metadata_contract_sha256']
        and root['peer_sha256']==peer_sha and root['producer_sha256']==plan['input_sha256'][ROOT_PRODUCER],
        'ACYCLIC_APPROVALS')
    need(encoded(plan)==encoded(dict(draft,status='FROZEN',approval_sha256=plan['approval_sha256'])),'ONLY_FREEZE_STATUS_APPROVALS')


def checkpoint_shapes():
    return {'constructor_C0':(1204,),'coordinate_scales':(1204,),'solver_Q0':(1204,),'entry_C0':(1204,),
        'times':(10,),'solver_coordinates':(10,922),'full_concentrations':(10,1204),
        'point_birth_rates':(11,8),'literal_birth_rates':(11,8),'point_direct_qprime':(11,922),
        'point_reduced_qprime':(11,922),'quadrature_amounts':(9,),'quadrature_errors':(9,),
        'quadrature_evaluations':(9,),'last_solver_time':(1,),'last_solver_coordinates':(922,)}


def raw_forecast():
    """Value-independent ZIP_STORED forecast, manufactured in RAM only."""
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_STORED,allowZip64=False) as archive:
        for case in CASES:
            for field,shape in checkpoint_shapes().items():
                values=np.zeros(shape,dtype='<u8' if field=='quadrature_evaluations' else '<f8')
                item=io.BytesIO();np.lib.format.write_array(item,values,allow_pickle=False)
                archive.writestr(case+'_'+field+'.npy',item.getvalue())
    complete=len(buffer.getvalue())+10000*200+4*1024+65536
    need(complete<=3670016,'REGISTERED_RAW_FORECAST')
    return complete


def phase_inventory():
    records={};inodes=set()
    for name in PHASE_FILES:
        path=ROOT/name
        if not path.exists():
            need(not path.is_symlink(),'NO_DANGLING_PHASE_SYMLINK');continue
        item=path.lstat();identity=(item.st_dev,item.st_ino)
        need(stat.S_ISREG(item.st_mode) and not path.is_symlink() and path.resolve()==path
            and item.st_nlink==1 and identity not in inodes,'UNIQUE_REGULAR_PHASE_PATH')
        inodes.add(identity);records[name]=item.st_size
    return records


def project_bound(nonphase_bytes,phase_bytes,other_reserves,extra=0):
    need(all(type(value) is int and value>=0 for value in (nonphase_bytes,phase_bytes,other_reserves,extra)),
        'PROJECT_MEASUREMENT')
    need(phase_bytes+extra<=4194304,'PHASE_CAP')
    return nonphase_bytes+4194304+other_reserves


def resource_probe():
    memory=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
        if line.startswith('MemAvailable:'))
    usage=resource.getrusage(resource.RUSAGE_SELF)
    return {'free':shutil.disk_usage(ROOT).free,'memory':memory,
        'cpu':usage.ru_utime+usage.ru_stime,'rss':usage.ru_maxrss*1024}


def resources(plan,extra=0,pre=True,baseline=None,scan=True):
    """Credit only current disjoint project-contained files against this phase cap."""
    need(type(extra) is int and extra>=0,'PENDING_BYTES')
    policy=read(POLICY);scope=policy[PHASE+'_scope'];present=phase_inventory();actual=sum(present.values())
    groups=((AUTHOR_FILES,98304),((SAVED_PRODUCER,SAVED_TEST,SAVED_REVIEW),131072),
        ((ROOT_PRODUCER,),16384),((MONITOR,LAUNCH,LOG,EXIT),24576),
        ((DRAFT,FINAL,ROOT_REVIEW,PEER_REVIEW),32768),((RESULT,),65536),((FINDINGS,),12288),
        ((CLOSURE,),8192),(RAW_FILES,3670016))
    need(all(sum(present.get(name,0) for name in names)<=cap for names,cap in groups),'COMPONENT_CAP')
    need(actual+extra<=4194304 and scope['maximum_complete_bytes']==4194304,'PHASE_CAP')
    # Exclude only the exact owned paths, then charge their FULL cap. This is
    # equivalent to safe current-phase credit without racing an NPZ/log append.
    if scan:
        nonphase=0
        for path in ROOT.rglob('*'):
            if path.relative_to(ROOT).as_posix() not in PHASE_FILES and path.is_file():
                nonphase+=path.stat().st_size
        if baseline is not None:
            baseline['nonphase']=max(nonphase,baseline.get('nonphase',0));nonphase=baseline['nonphase']
    else:
        need(type(baseline) is dict and type(baseline.get('nonphase')) is int,'EXPLICIT_RESOURCE_BASELINE')
        nonphase=baseline['nonphase']
    future=sum(row['remaining_bytes'] for row in policy['open_phases'].values())
    future+=policy['reserved_future_output_bytes']+sum(policy['new_private_caches'].values())
    current_reserved=policy['open_phases'][PHASE]['remaining_bytes']
    need(current_reserved==4194304,'CURRENT_RESERVE')
    other=future-current_reserved
    upper=project_bound(nonphase,actual,other,extra)
    probe=resource_probe();free=probe['free'];memory=probe['memory']
    need(upper<=policy['maximum_project_path_visible_bytes']
        and free-future-extra>=policy['minimum_filesystem_free_bytes']
        and memory>=LIMITS['prelaunch_MemAvailable_bytes' if pre else 'live_MemAvailable_bytes']
        and probe['cpu']<=600 and probe['rss']<=2684354560,'RESOURCE_ENVELOPE')
    return {'phase_bytes':actual,'project_composed_snapshot_bytes':nonphase+actual,
        'project_snapshot_basis':'nonphase scan plus separately measured phase inventory; not atomic',
        'nonphase_scan_performed':scan,
        'nonphase_project_bytes':nonphase,'project_upper_bound':upper,
        'current_phase_credit_bytes':actual,'reserved_remaining_bytes':future,
        'filesystem_free_bytes':free,'MemAvailable_bytes':memory}


def authenticate(plan,libraries=False):
    for name,checksum in plan['input_sha256'].items():public_identity(name,checksum)
    if libraries:return verify_libraries()


def record_files(site,folder,module_name):
    """Hash every RECORD-covered file; explicitly snapshot unanchored generated pyc."""
    site,folder=Path(site),Path(folder);record=folder/'RECORD'
    aggregate=hashlib.sha256();count=total=0;unhashed=[];generated={};seen=set()
    with record.open(newline='') as handle:
        for relative,checksum,width in csv.reader(handle):
            path=(site/relative).resolve()
            need(relative not in seen and path.is_relative_to(site.parents[2]) and path.is_file(),'RECORD_PATH')
            seen.add(relative)
            if not checksum:
                if path==record.resolve():need(width=='','UNHASHED_RECORD_ENTRY')
                else:
                    need(path.is_relative_to(site/module_name) and path.parent.name=='__pycache__'
                        and path.suffix=='.pyc','UNHASHED_RECORD_ENTRY')
                    need(not width or width==str(path.stat().st_size),'GENERATED_RECORD_SIZE')
                    generated[relative]={'bytes':path.stat().st_size,'sha256':digest(path),
                        'historical_content_hash_anchored':False}
                unhashed.append(relative);continue
            algorithm,payload=checksum.split('=',1);need(algorithm=='sha256','RECORD_ALGORITHM')
            raw=bytes.fromhex(digest(path));need(base64.urlsafe_b64encode(raw).decode().rstrip('=')==payload
                and str(path.stat().st_size)==width,'RECORD_CONTENT')
            aggregate.update(relative.encode()+b'\0'+raw);count+=1;total+=int(width)
    return {'files':count,'bytes':total,'aggregate_sha256':aggregate.hexdigest(),
        'unhashed_record_entries':unhashed,'generated_unanchored_artifacts':generated}


def verify_libraries():
    """Actual gate only. Existing packages are checked, never installed or modified."""
    shared=shared_metadata();rr=read(RR_ENVIRONMENT)['packages']['libroadrunner']
    site=ROOT/'.venv/lib/python3.11/site-packages'
    expected={'numpy':('2.4.6',shared['numpy']['dist_info'],shared['numpy']['metadata_sha256'],shared['numpy']['record_sha256']),
        'scipy':('1.17.1',shared['scipy']['dist_info'],shared['scipy']['metadata_sha256'],shared['scipy']['record_sha256']),
        'libroadrunner':('2.10.0',rr['metadata_path'],rr['METADATA_sha256'],rr['RECORD_sha256']),
        'python-libsbml':('5.21.2',None,None,None)}
    records={}
    for name,(version,dist_info,metadata_sha,record_sha) in expected.items():
        need(importlib.metadata.version(name)==version,'LIBRARY_VERSION')
        folder=Path(dist_info) if dist_info is not None else Path(importlib.metadata.distribution(name)._path)
        need(folder.parent==site and not folder.is_symlink(),'LIBRARY_LOCATION')
        metadata,record=folder/'METADATA',folder/'RECORD'
        observed_metadata,observed_record=digest(metadata),digest(record)
        if metadata_sha is not None:need((observed_metadata,observed_record)==(metadata_sha,record_sha),'LIBRARY_PIN')
        module_name={'libroadrunner':'roadrunner','python-libsbml':'libsbml'}.get(name,name)
        records[name]={'version':version,'site_root':str(site),'metadata_sha256':observed_metadata,
            'record_sha256':observed_record,**record_files(site,folder,module_name),
            'historical_installed_record_anchored':metadata_sha is not None,
            'vendor_wheel_provenance_claimed':False}
    overlay=read(OVERLAY)
    need(overlay['base_receipt_sha256']==FIXED_PINS[ENVIRONMENT],'BASE_LIBRARY_RECEIPT')
    for name in ('numpy','scipy'):
        accepted=overlay['read_only_reuse_verification'][name];actual=records[name]
        translation={'files':'record_verified_files','bytes':'record_verified_bytes',
            'aggregate_sha256':'ordered_path_sha256_aggregate','unhashed_record_entries':'unhashed_record_entries'}
        need(all(actual[key]==accepted[other] for key,other in translation.items()),
            'NUMERIC_LIBRARY_AGGREGATE')
    return records


def old_cache_snapshot():
    summary=read(V5_SUMMARY);review=read(V5_REVIEW);plan=read(V5_PLAN)
    need(summary['passed'] is review['passed'] is True and summary['protocol_sha256']==FIXED_PINS[V5_PLAN]
        and review['summary_sha256']==FIXED_PINS[V5_SUMMARY]
        and [row['name'] for row in plan['conditions'][:4]]==list(CASES),'ACCEPTED_V5_PUBLIC_GRAPH')
    expected=summary['full_state_journal'];need(expected['path']==str(OLD_CACHE),'OLD_CACHE_PATH')
    need(OLD_CACHE.is_dir() and not OLD_CACHE.is_symlink() and stat.S_IMODE(OLD_CACHE.stat().st_mode)==0o700,'OLD_CACHE_DIRECTORY')
    observed={}
    for path in sorted(OLD_CACHE.iterdir()):
        item=path.lstat()
        need(stat.S_ISREG(item.st_mode) and not path.is_symlink() and item.st_uid==os.getuid()
            and stat.S_IMODE(item.st_mode)==0o600 and item.st_nlink==1,'OLD_CACHE_FILE_MODE')
        observed[path.name]={'bytes':item.st_size,'allocated_bytes':item.st_blocks*512,'sha256':digest(path)}
    need(observed==expected['inventory'] and len(observed)==7,'OLD_CACHE_SNAPSHOT')
    return observed


def load_runtime():
    """Actual gate only; explicit held classes, never an old orchestrator/main."""
    sys.path.insert(0,str(ROOT/'src'))
    import libsbml
    import roadrunner
    import scipy
    from scipy.integrate import BDF, quad
    from vhcell.analytic_source_binding import capture_entry,ProjectedCoordinates,ReducedBirthRHS,ProjectedAmountRHS
    from vhcell.analytic_promoters import PromoterSchedule
    from vhcell.expression_events import BirthEvent,NativeBirthEvents
    from vhcell.expression_amounts import coordinates_from_sbml,AmountCoordinates
    from vhcell.signaling_sparse import BoundedSparseJacobian
    from vhcell.signaling import LIGANDS
    from vhcell.spry2_integration import native_tolerances
    forcing=runpy.run_path(str(ROOT/FORCING),run_name='held_native_projected_forcing')
    DenseStep,PiecewiseProjection,native_birth_rate=(forcing[name] for name in
        ('DenseStep','PiecewiseProjection','native_birth_rate'))
    origins=module_origins((np,scipy,libsbml,roadrunner))
    return SimpleNamespace(**locals())


def module_origins(modules):
    site=ROOT/'.venv/lib/python3.11/site-packages';origins={}
    distributions={'numpy':'numpy','scipy':'scipy','libsbml':'python-libsbml','roadrunner':'libroadrunner'}
    for module in modules:
        name=module.__name__;folder=Path(importlib.metadata.distribution(distributions[name])._path)
        with (folder/'RECORD').open(newline='') as handle:
            registered={(site/row[0]).resolve() for row in csv.reader(handle)}
        actual=Path(module.__file__).resolve();spec=Path(module.__spec__.origin).resolve()
        need(actual.is_relative_to(site) and spec.is_relative_to(site)
            and actual in registered and spec in registered,'IMPORTED_LIBRARY_ORIGIN')
        origins[name]={'file':str(actual),'spec_origin':str(spec),'version':importlib.metadata.version(distributions[name])}
    return origins


def math_tree(node,lib):
    if node.isName():return ['name',node.getName()]
    if node.isInteger():return ['number',float(node.getInteger())]
    if node.isReal():return ['number',float(node.getReal())]
    operators={lib.AST_PLUS:'+',lib.AST_MINUS:'-',lib.AST_TIMES:'*',lib.AST_DIVIDE:'/',
        lib.AST_POWER:'^',lib.AST_FUNCTION_POWER:'^'}
    need(node.getType() in operators,'UNSUPPORTED_LITERAL_MATH')
    return [operators[node.getType()],*[math_tree(node.getChild(i),lib) for i in range(node.getNumChildren())]]


def math_signature(tree):
    """Normalize only ordered associative syntax for the structural law gate."""
    if tree[0] in ('name','number'):return tree
    children=[]
    for child in tree[1:]:
        normalized=math_signature(child)
        if tree[0] in ('+','*') and normalized[0]==tree[0]:children.extend(normalized[1:])
        else:children.append(normalized)
    return [tree[0],*children]


def make_bundle(runtime,case,source,registry):
    """Construct untouched source and its original encode/decode entry explicitly."""
    events=tuple(runtime.BirthEvent(*event) for event in EVENTS)
    ligands={name:(1. if name=='E' and case.startswith('EGF_') else 0.) for name in runtime.LIGANDS}
    observer=runtime.NativeBirthEvents(source,ligands,events)
    need(len(observer.base.species)==1196 and len(observer.species)==1204,'NATIVE_FULL_IDENTITIES')
    mrnas=[name for name in observer.base.species if name.startswith('m_')]
    original=runtime.coordinates_from_sbml(source,observer.base.species,observer.base.initial_state,mrnas)
    full_map=runtime.AmountCoordinates(observer.species,[*original.compartments,*(['Cytoplasm']*8)],
        original.volumes,observer.initial_state,mrnas,promoter_conservation_verified=True)
    entry=runtime.capture_entry(full_map,observer.initial_state)
    document=runtime.libsbml.readSBMLFromString(source);model=document.getModel();rr=observer.base.roadrunner
    constants={};constant_rows=[]
    for items,getter,kind in ((model.getListOfParameters(),'getValue','parameter'),
                            (model.getListOfCompartments(),'getSize','compartment')):
        for item in items:
            expected=float(getattr(item,getter)());actual=float(rr[item.getId()])
            need(item.getConstant() and math.isfinite(actual) and actual==expected,'UNCHANGED_RUNTIME_CONSTANT')
            constants[item.getId()]=actual;constant_rows.append([kind,item.getId(),actual])
    parameters={name:constants[name] for row in registry['promoter_rows'] for name in row[4:6]}
    volumes={row[2]:constants[row[2]] for row in registry['promoter_rows']}
    schedule=runtime.PromoterSchedule(registry,observer.base.species,entry['entry_C0'][:1196],
        parameters,volumes,expected_source_sha256=FIXED_PINS[SOURCE])
    native=runtime.ReducedBirthRHS(observer,schedule,entry,tuple(event[0] for event in EVENTS))
    coordinates=runtime.ProjectedCoordinates(full_map,native.kept_indices)
    amounts=runtime.ProjectedAmountRHS(native,coordinates,entry['solver_Q0'][list(native.kept_indices)])
    need(len(native.species)==922 and len(schedule.promoter_indices)==282,'REDUCED922_IDENTITIES')
    projection=tuple(native.species.index(name) for name in ('m_DUSP6','EIF4E'))
    qconstants={'kappa':constants['k94_1'],'Km':constants['k94_2'],'source_volume':observer.volume_litre,
        'concentration_unit':'nM','clock_unit':'source_second','provenance':PHASE+'/'+case}
    need(qconstants['kappa']>=0 and qconstants['Km']>0 and qconstants['source_volume']>0,'POSITIVE_NATIVE_LAW_CONSTANTS')
    expressions=[math_tree(model.getReaction(event[1]).getKineticLaw().getMath(),runtime.libsbml) for event in EVENTS]
    expected=runtime.libsbml.parseL3Formula('k94_1*m_DUSP6*(EIF4E/(k94_2+EIF4E))*Cytoplasm')
    need(math_signature(expressions[3])==math_signature(math_tree(expected,runtime.libsbml)),'LITERAL_VTL92_BINDING')
    used=set()
    def collect(tree):
        if tree[0]=='name':used.add(tree[1])
        elif tree[0]!='number':
            for child in tree[1:]:collect(child)
    for tree in expressions:collect(tree)
    literal_constants={name:value for name,value in constants.items() if name in used}
    tail=float(model.getSpecies('m_SPRY2').getInitialConcentration())*math.exp(-constants['k2929']*TIMES[-1])
    absolute=coordinates.scaled_atol(runtime.native_tolerances(full_map,tail)[list(native.kept_indices)])
    jacobian=runtime.BoundedSparseJacobian(native)
    def jac(time,Q):return coordinates.push_jacobian(jacobian(time,coordinates.decode(Q)))
    return SimpleNamespace(observer=observer,native=native,coordinates=coordinates,amounts=amounts,
        full_map=full_map,entry=entry,projection=projection,qconstants=qconstants,expressions=expressions,
        literal_constants=literal_constants,promoter_parameters=parameters,promoter_volumes=volumes,
        promoter_indices=list(schedule.promoter_indices),absolute=absolute,jac=jac,document=document,
        constant_identity={'count':len(constant_rows),'sha256':hashlib.sha256(encoded(constant_rows)).hexdigest()})


def projected_step(runtime,dense,bundle,case):
    indices=list(bundle.projection)
    return runtime.DenseStep(t_old=float(dense.t_old),t=float(dense.t),D=np.asarray(dense.D)[:,indices],
        t_shift=np.asarray(dense.t_shift),denom=np.asarray(dense.denom),
        coordinate_scales=tuple(float(value) for value in bundle.coordinates.scales[indices]),
        coordinates=('m_DUSP6','EIF4E'),amount_basis='retained_native_amount_coordinates',
        concentration_unit='nM',clock_unit='source_second',provenance=PHASE+'/'+case)


def rounded_rate(runtime,step,qconstants,time):
    m,E=step.evaluate_concentrations(float(time))
    return runtime.native_birth_rate(float(m),float(E),**qconstants)


def preserve_points(bundle,times,Qs,journal,case):
    direct=[];reduced=[];rates=[];literal=[]
    point_Qs=[bundle.amounts.initial_state,*Qs]
    point_times=[0.,*times]
    try:
        for time,Q in zip(point_times,point_Qs):
            full=bundle.native.reconstruct(float(time),bundle.coordinates.decode(Q))
            derivative=np.asarray(bundle.observer(float(time),full))
            direct.append((derivative*bundle.full_map.scales)[list(bundle.native.kept_indices)].copy())
            rates.append(derivative[-8:]*bundle.observer.volume_litre*1e-9)
            reduced.append(np.asarray(bundle.amounts(float(time),Q)).copy())
            values={**bundle.literal_constants,**dict(zip(bundle.observer.species,full))}
            literal.append([evaluate_expression(tree,values)*1e-9 for tree in bundle.expressions])
    finally:
        for name,array in (('point_direct_qprime',direct),('point_reduced_qprime',reduced),
                           ('point_birth_rates',rates),('literal_birth_rates',literal)):
            journal.add(case+'_'+name,np.asarray(array,dtype=float))
    need(len(point_Qs)==11,'COMPLETE_ELEVEN_POINTS');require_qprime(np.asarray(direct),np.asarray(reduced))
    rate_error=scaled_error(rates,literal,1e-40,1e-12)
    need(rate_error<=1 and np.min(rates)>=0,'ALL_EIGHT_LITERAL_RATES')
    return np.asarray(rates),{'qprime_bitwise_equal':True,'points':11,'literal_rate_error':rate_error}


def run_case(runtime,bundle,case,writer,journal,ledger,case_record,probe):
    """A fake bundle/BDF/quad can exercise this entire lifecycle without a model."""
    returned_times=[];Qs=[];fulls=[];steps=[];totals=np.zeros(9);errors=np.zeros(9)
    evaluations=np.zeros(9,dtype=np.uint64);coverage=[Fraction() for _ in range(9)]
    certificate_digest=hashlib.sha256();certificate_count=0;solver=None;pending=0;primary_failure=None
    case_record.update(completed=False,quadrature_complete=False,accepted_steps=0,certificate_count=0)
    try:
        for field in ('constructor_C0','solver_Q0','entry_C0'):
            journal.add(case+'_'+field,np.asarray(bundle.entry[field]).copy())
        journal.add(case+'_coordinate_scales',np.asarray(bundle.entry['scales']).copy())
        solver=runtime.BDF(bundle.amounts,0.,bundle.amounts.initial_state.copy(),TIMES[-1],
            rtol=1e-9 if case.endswith('_tight') else 1e-7,atol=bundle.absolute,jac=bundle.jac)
        while solver.status=='running':
            probe();need(ledger['steps']<10000,'AGGREGATE_STEP_CAP')
            before_time=float(solver.t)
            message=solver.step()
            need(solver.status!='failed','NATIVE_BDF_FAILURE:'+str(message))
            if solver.t>before_time:
                need(solver.t_old==before_time,'ACCEPTED_STEP_START')
                dense=solver.dense_output();projection=projected_step(runtime,dense,bundle,case)
                writer.append(projection);steps.append(projection);case_record['accepted_steps']+=1
                while pending<len(TIMES) and TIMES[pending]<=solver.t:
                    time=TIMES[pending]
                    need(time>=dense.t_old,'CHECKPOINT_INTERVAL_OWNERSHIP')
                    Q=np.asarray(dense(float(time))).copy()
                    returned_times.append(time);Qs.append(Q)
                    fulls.append(bundle.native.reconstruct(time,bundle.coordinates.decode(Q)))
                    pending+=1
                certificate=projection.certify_nonnegative(max_depth=12,max_nodes=4096)
                certificate_digest.update(encoded(certificate));certificate_digest.update(b'\n');certificate_count+=1
                need(certificate['status']=='pass','DENSE_SIGN_'+certificate['status'].upper())
                for index,left,right in interval_pieces(projection.t_old,projection.t):
                    function=lambda t:rounded_rate(runtime,projection,bundle.qconstants,t)
                    integrate_piece(function,index,left,right,runtime.quad,totals,errors,evaluations,coverage)
        need(solver.status=='finished' and pending==10,'FULL_SOURCE_GRID')
    except Exception as error:
        primary_failure=error;raise
    finally:
        finalization_errors=[]
        try:writer.close()
        except Exception as error:finalization_errors.append(error)
        for field,array in (('times',np.asarray(returned_times,dtype=float)),
            ('solver_coordinates',np.asarray(Qs) if Qs else np.empty((0,922))),
            ('full_concentrations',np.asarray(fulls) if fulls else np.empty((0,1204))),
            ('quadrature_amounts',totals),('quadrature_errors',errors),('quadrature_evaluations',evaluations),
            ('last_solver_time',np.asarray([float(solver.t)] if solver is not None else [],dtype=float)),
            ('last_solver_coordinates',np.asarray(solver.y).copy() if solver is not None else np.asarray([],dtype=float))):
            try:journal.add(case+'_'+field,array)
            except Exception as error:finalization_errors.append(error)
        case_record.update(certificate_count=certificate_count,certificate_reports_sha256=certificate_digest.hexdigest(),
            coverage_source_seconds=[str(value) for value in coverage],quadrature_evaluations=evaluations.tolist(),
            solver_counts={name:int(getattr(solver,name,0)) for name in ('nfev','njev','nlu')})
        if finalization_errors:
            case_record['finalization_failures']=[failure_record(error) for error in finalization_errors]
            if primary_failure is None:raise finalization_errors[0]
    need(np.asarray(Qs).shape==(10,922) and np.asarray(fulls).shape==(10,1204)
        and np.isfinite(Qs).all() and np.isfinite(fulls).all(),'FINITE_COMPLETE_CHECKPOINTS')
    last=np.asarray(solver.y)
    need(last.shape==(922,) and last.dtype==np.dtype('float64') and np.isfinite(last).all(),'LAST_SOLVER_STATE_DOMAIN')
    case_record['last_state_error']=scaled_error(last,np.asarray(Qs)[-1],bundle.absolute,
        1e-9 if case.endswith('_tight') else 1e-7)
    need(case_record['last_state_error']<=1,'LAST_SOLVER_STATE_TOLERANCE')
    need(np.min(np.asarray(fulls)[:,:1196])>=-1e-9,'NATIVE_STATE_FLOOR')
    counters=np.asarray(Qs)[:,-8:];increments=np.diff(counters,axis=0)
    case_record['counter_diagnostics']={'minimum_value_mol':float(np.min(counters)),
        'minimum_increment_mol':float(np.min(increments)),'negative_values':int(np.count_nonzero(counters<0)),
        'negative_increments':int(np.count_nonzero(increments<0)),'clipped':False}
    need(np.min(counters)>=CRITERIA['counter_value_floor_mol']
        and np.min(increments)>=CRITERIA['counter_increment_floor_mol'],'ALL_EIGHT_COUNTER_DOMAIN')
    need(coverage==[Fraction.from_float(b)-Fraction.from_float(a) for a,b in zip(TIMES,TIMES[1:])],
        'FULL_QUADRATURE_COVERAGE')
    rates,points=preserve_points(bundle,returned_times,Qs,journal,case)
    projection_errors=[];q_errors=[]
    piece=runtime.PiecewiseProjection(steps,knot_owner='right')
    for time,Q,actual_rate in zip(returned_times,Qs,rates[1:,3]):
        two=piece.evaluate_amounts(float(time));full=np.asarray(Q)[list(bundle.projection)]
        projection_errors.append(scaled_error(two,full,1e-40,1e-12))
        q_errors.append(scaled_error(np.asarray([rounded_rate(runtime,steps[piece.step_index(float(time))],bundle.qconstants,time)]),
            np.asarray([actual_rate]),1e-40,1e-12))
    counter=np.asarray(Qs)[:,-5]
    counter_differences=np.diff(counter)
    integral_error=scaled_error(totals,counter_differences,1e-26,1e-5)
    need(np.min(counter_differences)>=-1e-28 and max(projection_errors+q_errors+[integral_error])<=1,
        'PROJECTED_SOURCE_AND_INTEGRAL_CRITERIA')
    case_record.update(completed=True,quadrature_complete=True,point_check=points,
        projection_error=max(projection_errors),projected_q_error=max(q_errors),quadrature_counter_error=integral_error)
    return SimpleNamespace(times=np.asarray(returned_times),Q=np.asarray(Qs),full=np.asarray(fulls),rates=rates[1:],
        steps=steps,totals=totals,volume=bundle.observer.volume_litre,qconstants=bundle.qconstants)


def compare_pair(runtime,standard,tight):
    native=scaled_error(standard.full[:,:1196],tight.full[:,:1196],1e-6,.005)
    counters=scaled_error(standard.Q[:,-8:],tight.Q[:,-8:],1e-26,1e-5)
    knots=sorted({time for trace in (standard,tight) for step in trace.steps for time in (step.t_old,step.t)})
    queries=sorted(set([*knots,*[(a+b)/2 for a,b in zip(knots,knots[1:])],*TIMES]))
    curves=[runtime.PiecewiseProjection(trace.steps,knot_owner='right') for trace in (standard,tight)]
    rates=[]
    for trace,curve in zip((standard,tight),curves):
        rates.append(np.asarray([rounded_rate(runtime,trace.steps[curve.step_index(float(t))],trace.qconstants,t)
            for t in queries]))
    q=scaled_error(rates[0],rates[1],1e-26/86400,1e-5)
    amounts=scaled_error(standard.totals,tight.totals,1e-26,1e-5)
    need(max(native,counters,q,amounts)<=1,'SOURCE_STANDARD_TIGHT_COMPARISON')
    return {'native':native,'all_eight_counters':counters,'projected_q_diagnostic':q,
        'quadrature_amounts':amounts,'diagnostic_queries':len(queries),
        'diagnostic_query_sha256':hashlib.sha256(np.asarray(queries,dtype='<f8').tobytes()).hexdigest(),
        'global_error_bound_claimed':False}


def failure_record(error):
    text=str(error)
    return {'type':type(error).__name__[:48],'message':text[:240],
        'complete_message_sha256':hashlib.sha256(text.encode(errors='replace')).hexdigest()}


def write_exclusive(name,body,cap,guard):
    need(len(body)<=cap,'PUBLICATION_CAP');guard(len(body))
    path=ROOT/name
    with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb') as handle:
        written=handle.write(body);handle.flush();os.fsync(handle.fileno())
        need(written==len(body),'PUBLICATION_SHORT_WRITE')


def bounded_result(record):
    payload=encoded(record)
    if len(payload)<=65536:return payload
    fallback={key:record.get(key) for key in ('protocol_sha256','peer_sha256','metadata_contract_sha256',
        'input_sha256','approval_sha256','raw_artifacts','all_pins_unchanged_after','old_cache_unchanged_after',
        'library_state_unchanged_after','final_check_failure','elapsed_seconds')}
    fallback.update(schema='native_dusp6_dense_source_result_v1',passed=False,
        failure={'type':'ValueError','message':'RESULT_CAP'},pre_publication_failure=record.get('failure'),
        candidate_bytes=len(payload),candidate_sha256=hashlib.sha256(payload).hexdigest())
    answer=encoded(fallback);need(len(answer)<=65536,'FALLBACK_RESULT_CAP')
    return answer


def main(plan_sha,peer_sha):
    started=time.monotonic()
    prior_handler=signal.getsignal(signal.SIGALRM)
    def expired(*_):raise TimeoutError('NATIVE_SOURCE_WORK_OR_WHOLE_WALL')
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,900.)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(600,600))
    plan=read(FINAL);require_plan(plan,frozen=True);verify_approvals(plan,plan_sha,peer_sha)
    report={'schema':'native_dusp6_dense_source_result_v1','passed':False,'failure':None,
        'protocol_sha256':plan_sha,'peer_sha256':peer_sha,'metadata_contract_sha256':plan['metadata_contract_sha256'],
        'input_sha256':plan['input_sha256'],'approval_sha256':plan['approval_sha256'],
        'cases':{},'all_pins_unchanged_after':False,'old_cache_unchanged_after':False,
        'library_state_unchanged_after':False,'physical_clock_validated':False,'new_metabolic_or_LP_solves':0}
    metadata={'schema':'native_dusp6_dense_source_metadata_v1','protocol_sha256':plan_sha,
        'metadata_contract_sha256':plan['metadata_contract_sha256'],'cases':{},'events':[list(e) for e in EVENTS],
        'times_source_seconds':list(TIMES),'checkpoint_fields':list(CHECKPOINT_FIELDS)}
    old_before=libraries_before=runtime=None;ledger={'steps':0};traces={};run_owned=False;baseline={}
    try:
        authenticate(plan);report['resources_before']=resources(plan,pre=True,baseline=baseline)
        libraries_before=verify_libraries();old_before=old_cache_snapshot()
        path=ROOT/RUN;need(not path.exists(),'FRESH_RUN_DIRECTORY');path.mkdir(mode=0o700);run_owned=True
        def raw_guard(extra):
            used=sum((ROOT/name).stat().st_size for name in RAW_FILES if (ROOT/name).is_file())
            need(used+extra<=3670016,'RAW_PARTITION_CAP')
            resources(plan,extra=extra,pre=False,baseline=baseline,scan=False)
        journal=ArrayJournal(ROOT/CHECKPOINTS,raw_guard)
        runtime=load_runtime();source=(ROOT/SOURCE).read_text();registry=read(REGISTRY)
        report['library_snapshot_before']=libraries_before;report['loaded_module_origins']=runtime.origins
        need(registry['source_sha256']==FIXED_PINS[SOURCE],'SOURCE_REGISTRY_BINDING')
        old_metadata=json.loads((OLD_CACHE/'species.json').read_bytes())
        need(old_metadata['shape']==[10,1202] and old_metadata['times']==list(TIMES),'V5_METADATA_LAYOUT')
        for case,stream in zip(CASES,STREAMS):
            authenticate(plan);resources(plan,pre=False,baseline=baseline)
            bundle=make_bundle(runtime,case,source,registry)
            if 'species' not in metadata:
                metadata.update(species=list(bundle.observer.species),kept_indices=list(bundle.native.kept_indices),
                    promoter_indices=bundle.promoter_indices,promoter_parameters=bundle.promoter_parameters,
                    promoter_volumes=bundle.promoter_volumes,literal_expressions=bundle.expressions,
                    literal_constants=bundle.literal_constants)
            need(metadata['species']==list(bundle.observer.species)
                and metadata['kept_indices']==list(bundle.native.kept_indices)
                and metadata['promoter_indices']==bundle.promoter_indices
                and metadata['promoter_parameters']==bundle.promoter_parameters
                and metadata['promoter_volumes']==bundle.promoter_volumes
                and metadata['literal_expressions']==bundle.expressions
                and metadata['literal_constants']==bundle.literal_constants
                and old_metadata['species']==list(bundle.observer.species[:1202]),'UNCHANGED_SPECIES_ORDERS')
            entry={'qconstants':bundle.qconstants,'projection_indices':list(bundle.projection),
                'projected_coordinate_scales':[float(bundle.coordinates.scales[i]) for i in bundle.projection],
                'runtime_constant_identity':bundle.constant_identity}
            metadata['cases'][case]=entry;report['cases'][case]={}
            header=stream_header(case,plan_sha,plan['metadata_contract_sha256'],entry['projected_coordinate_scales'])
            writer=DenseWriter(ROOT/stream,header,raw_guard,ledger)
            trace=run_case(runtime,bundle,case,writer,journal,ledger,report['cases'][case],
                lambda:resources(plan,pre=False,baseline=baseline,scan=False))
            reference=np.load(OLD_CACHE/(case+'.npy'),allow_pickle=False)
            need(reference.dtype==np.dtype('<f8'),'V5_ARRAY_DTYPE')
            report['cases'][case]['V5_comparison']=compare_v5(trace.full,trace.Q,reference,trace.volume)
            traces[case]=trace
            resources(plan,pre=False,baseline=baseline)
            # Release the native JIT per case; retained histories are two-row only.
            del bundle,reference
        need(len(journal.names)==64 and ledger['steps']<=10000,'COMPLETE_RAW_NAMESPACE')
        report['paired_comparisons']={prefix:compare_pair(runtime,traces[prefix],traces[prefix+'_tight'])
            for prefix in ('no_EGF','EGF_1nM')}
        report['accepted_steps']=ledger['steps'];report['passed']=True
    except Exception as error:
        report['passed']=False;report['failure']=failure_record(error)
    try:
        signal.setitimer(signal.ITIMER_REAL,max(.001,930-(time.monotonic()-started)))
        metadata['case_diagnostics']=report['cases'];metadata['source_stage_passed']=report['passed']
        metadata['precedes_final_checks_and_publication']=True
        metadata['accepted_steps']=ledger['steps']
        if run_owned:
            write_exclusive(METADATA,encoded(metadata),65536,raw_guard)
        authenticate(plan);verify_approvals(plan,plan_sha,peer_sha)
        if old_before is not None:
            need(old_cache_snapshot()==old_before,'OLD_CACHE_CHANGED_AFTER');report['old_cache_unchanged_after']=True
        if libraries_before is not None:
            need(verify_libraries()==libraries_before,'LIBRARY_STATE_CHANGED_AFTER');report['library_state_unchanged_after']=True
        report['all_pins_unchanged_after']=True
        if runtime is not None:
            need(module_origins((runtime.np,runtime.scipy,runtime.libsbml,runtime.roadrunner))==runtime.origins,
                'LOADED_MODULE_ORIGINS_CHANGED')
        report['resources_after']=resources(plan,pre=False,baseline=baseline)
        need(time.monotonic()-started<930,'WHOLE_SOURCE_WALL')
    except Exception as error:
        report['passed']=False;report['final_check_failure']=failure_record(error)
        if report['failure'] is None:report['failure']=report['final_check_failure']
    try:
        report['raw_artifacts']={name:{'bytes':(ROOT/name).stat().st_size,'sha256':digest(ROOT/name)}
            for name in RAW_FILES if (ROOT/name).is_file()}
        report['raw_absent']=[name for name in RAW_FILES if not (ROOT/name).exists()]
        if report['passed']:need(not report['raw_absent'],'COMPLETE_RAW_FILES')
    except Exception as error:
        report['passed']=False;report['artifact_binding_failure']=failure_record(error)
        if report['failure'] is None:report['failure']=report['artifact_binding_failure']
    report['elapsed_seconds']=float(time.monotonic()-started)
    payload=bounded_result(report)
    try:
        write_exclusive(RESULT,payload,65536,
            lambda amount:resources(plan,extra=amount,pre=False,baseline=baseline,scan=False))
    finally:
        signal.setitimer(signal.ITIMER_REAL,0.);signal.signal(signal.SIGALRM,prior_handler)
    return 0 if json.loads(payload)['passed'] else 1


if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('PLAN_SHA PEER_SHA required')
    raise SystemExit(main(sys.argv[1],sys.argv[2]))
