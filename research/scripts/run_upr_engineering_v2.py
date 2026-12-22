"""Pinned source-coordinate UPR diagnostic; native calls require a frozen plan."""
import argparse
import base64
import csv
import gc
import hashlib
from importlib.metadata import distribution,version
import json
import os
from pathlib import Path
import resource
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from vhcell.upr_engineering import CRITERIA as V1_CRITERIA,STRICT_INPUTS,FREE_ALIASES,save_raw,returned_values,assess,compare,json_safe

CRITERIA={**V1_CRITERIA,'standard_rtol':1e-10,'standard_atol':1e-13,'tight_rtol':1e-12,'tight_atol':1e-15}

SOURCE=Path('/home/ubuntu/.cache/vhcell-upr-source-v1/BIOMD0000000446.xml')
SOURCE_SHA='c9b1295dd0b9d34494cf471d06ad61607ccab87e950db67a21f64833eff64b31'
JOURNAL=Path('/home/ubuntu/.cache/vhcell-upr-full-v2')
JOB=ROOT/'runs/upr_engineering_v2'
RESOURCE='results/resource_budget_phase_v29.json'
RESOURCE_SHA='4a09dd33a926a7357053b48966ff4069f7ee016207e016010864a0b70c51f777'
GRID=[float(i) for i in range(101)]
CASES=[{'name':f'extATT{a}_switch{s}','extATT':a,'switch':s} for a in [0,1] for s in [0,1]]
RUNS=[c['name']+'_'+t for c in CASES for t in ['standard','tight']]
LIMITS={'CPU_seconds':180,'child_wall_seconds':270,'whole_wall_seconds':300,'grace_seconds':5,
    'RSS_bytes':1073741824,'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944,
    'complete_phase_bytes':262144,'private_journal_bytes':1048576,'metadata_bytes':65536,'log_bytes':4096}
FIXED_HISTORY={'models/upr_engineering_v1.json': '199ad7ee78cc32b2d9a5dc7b07bb112a5d35c33e87d2c86b595296865e977224', 'runs/upr_engineering_v1/summary.json': 'aa94dcbce02a3dd6d222b6a6d3a7ee3b57ca8835766a7e74e2c831bddf5b7bd3', 'runs/upr_engineering_v1/exit.json': '3e13c9a67d9dc4c53c389bf8bf434e656fdf48d49c43a5bd609d132035919ef3', 'results/upr_engineering_preservation_v1.json': 'e7a4b47c1937d31911ac0b63700c4d60fc686f0317c33ffebd6893422cf0d39e', 'results/upr_saved_review_v1.json': 'fbc1861fa33ac183c1a5657b3eb3041eee65a96e47345ea40b558f5365ca7156', 'scripts/run_upr_engineering_v1.py': 'aafb4bd6b3be59fc9e89304cc5a3110ab873ba3109e5e5f32b10c183f338328f', 'scripts/launch_upr_engineering_v1.py': '2954cc2a2c2fee72d4b407b14a329cd85d4fd6e7333649fa9b7a2535b72eb48b', 'src/vhcell/upr_engineering.py': '4131fe5b3a2db798236f960317b752004aaf2235b090245c33f5f23da94feb07', '/home/ubuntu/.cache/vhcell-upr-full-v1/extATT0_switch0_tight.npy': '65a6d0555098939ef9d7c38f91cd57930c5c3c909566d377b3e43ea7ab51267b', '/home/ubuntu/.cache/vhcell-upr-full-v1/extATT0_switch0_standard.npy': '5f6cda88d99c0f41e3b12b2e0563f5fdeb6d344c8bb67680648c24640690b0b5', '/home/ubuntu/.cache/vhcell-upr-full-v1/metadata.json': 'aa5501acdb816c360fc047e0d1a6013a8065aee23d00e6efe31616dae2f3b70f'}
INPUTS=('src/vhcell/__init__.py','src/vhcell/upr_engineering.py','scripts/run_upr_engineering_v2.py',
    'scripts/launch_upr_engineering_v2.py','tests/test_upr_engineering_v2.py','docs/UPR_ENGINEERING_V2.md',
    'scripts/run_python.py','scripts/supervise_lm_payloads.py','tests/test_lm_payload_supervisor.py','requirements.lock.txt',
    'results/upr_source_acquisition_v1.json','results/upr_source_audit_v1.json','results/upr_source_preservation_v1.json',RESOURCE,
    str(SOURCE),str(SOURCE.with_name('README.md')),str(SOURCE.with_name('LICENSE.txt')),str(SOURCE.with_name('manifest.json')),*FIXED_HISTORY)
INPUTS=tuple(dict.fromkeys(INPUTS))
PHASE_FILES=('scripts/run_upr_engineering_v2.py', 'scripts/launch_upr_engineering_v2.py', 'tests/test_upr_engineering_v2.py', 'docs/UPR_ENGINEERING_V2.md', 'models/upr_engineering_v2_draft_v1.json', 'models/upr_engineering_v2.json', 'code_history/review_upr_engineering_root_v2.py', 'results/upr_engineering_root_review_v2.json', 'code_history/review_upr_prelaunch_v2.py', 'results/upr_prelaunch_review_v2.json', 'scripts/replay_upr_saved_v2.py', 'results/upr_saved_review_v2.json', 'runs/upr_engineering_v2/launch_record.json', 'runs/upr_engineering_v2/worker.log', 'runs/upr_engineering_v2/summary.json', 'runs/upr_engineering_v2/exit.json', 'docs/UPR_ENGINEERING_V2_RESULT.md', 'results/upr_engineering_preservation_v2.json')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def parameter_constants(parameters):
    """SBML L2 parameter constant defaults to true when omitted."""
    return {p.get('id'):float(p.get('value')) for p in parameters if p.get('constant','true')=='true'}


def source_profile():
    if sha(SOURCE)!=SOURCE_SHA:raise ValueError('Exact original XML required')
    audit=json.loads((ROOT/'results/upr_source_audit_v1.json').read_text())
    if not audit['passed'] or audit['source_XML_sha256']!=SOURCE_SHA:raise ValueError('Accepted static source audit required')
    xml=ET.parse(SOURCE).getroot();ns={'s':xml.tag.split('}')[0][1:]};m=xml.find('s:model',ns)
    species=list(m.find('s:listOfSpecies',ns));parameters=list(m.find('s:listOfParameters',ns))
    rules=[r.get('variable') for r in m.find('s:listOfRules',ns)]
    if len(species)!=27 or len(rules)!=11 or len(parameters)!=94:raise ValueError('Exact source ownership counts')
    if any(s.get('hasOnlySubstanceUnits')!='true' or s.get('initialAmount')!='0' for s in species):raise ValueError('Native amount-mode zero initializer required')
    constants=parameter_constants(parameters)
    if constants!=audit['constant_parameters'] or len(constants)!=83:raise ValueError('All original constants required')
    if any(constants[n]<=0 for n in ['J','K','eIF2aT','krcSplice','kATF4']):raise ValueError('Positive fixed domain constants required')
    return {'species':[s.get('id') for s in species],'assignments':rules,
        'reactions':[r.get('id') for r in m.find('s:listOfReactions',ns)],'parameters':constants,
        'compartments':{c.get('id'):float(c.get('size')) for c in m.find('s:listOfCompartments',ns)},
        'initial_amounts':[0.]*27,'source_sha256':SOURCE_SHA}


def package_pins():
    rows={}
    for name in ['numpy','libroadrunner']:
        d=distribution(name);info=Path(d._path)
        rows[name]={'version':d.version,'site_root':str(d.locate_file('')),'metadata_path':str(info),
            'METADATA_sha256':sha(info/'METADATA'),'RECORD_sha256':sha(info/'RECORD')}
    return rows


def require_history(pins):
    for name,expected in FIXED_HISTORY.items():
        path=Path(name) if Path(name).is_absolute() else ROOT/name
        if pins.get(name)!=expected or path.is_symlink() or sha(path)!=expected:raise ValueError('Immutable V1 failure/helper history changed: '+name)


def authenticate(plan):
    require_history(plan['input_sha256'])
    if set(plan['input_sha256'])!=set(INPUTS):raise ValueError('Exact dependency set required')
    for n,h in plan['input_sha256'].items():
        p=Path(n) if Path(n).is_absolute() else ROOT/n
        if p.is_symlink() or sha(p)!=h:raise ValueError('Pinned input changed: '+n)
    if plan['input_sha256'][RESOURCE]!=RESOURCE_SHA or plan['profile']!=source_profile():raise ValueError('Resource/source profile changed')
    if package_pins()!=plan['packages']:raise ValueError('Installed package metadata changed')
    # Authenticate existing installations without installing or importing RR.
    for row in plan['packages'].values():
        for relative,encoded,size in csv.reader((Path(row['metadata_path'])/'RECORD').read_text().splitlines()):
            if not encoded:continue
            algorithm,digest=encoded.split('=',1);p=Path(row['site_root'])/relative
            if algorithm!='sha256' or p.is_symlink() or p.stat().st_size!=int(size) or sha(p)!=base64.urlsafe_b64decode(digest+'='*(-len(digest)%4)).hex():raise ValueError('Installed RECORD mismatch: '+relative)


def require_plan(plan):
    if (plan.get('schema')!='upr_engineering_plan_v2' or plan.get('status')!='FROZEN' or plan.get('grid')!=GRID
            or plan.get('cases')!=CASES or plan.get('criteria')!=CRITERIA or plan.get('strict_domain_inputs')!=list(STRICT_INPUTS)
            or plan.get('limits')!=LIMITS or plan.get('phase_files')!=list(PHASE_FILES)
            or plan.get('run_directory')!=str(JOB.relative_to(ROOT)) or plan.get('private_journal')!=str(JOURNAL) or plan.get('history_sha256')!=FIXED_HISTORY):
        raise ValueError('Exact frozen source-coordinate engineering plan required')
    p=plan['profile']
    if (len(p['species']),len(p['assignments']),len(p['reactions']))!=(27,11,62):raise ValueError('Exact100 observation identities required')


def journal_inventory(hashes=True):
    if not JOURNAL.exists():return {'files':{},'logical_bytes':0,'allocated_bytes':0}
    paths=[JOURNAL,*JOURNAL.rglob('*')]
    allowed={'metadata.json',*(n+'.npy' for n in RUNS)};files={}
    for p in paths:
        if p.is_symlink() or p.stat().st_uid!=1000 or p.stat().st_mode&0o777!=(0o700 if p.is_dir() else 0o600):raise ValueError('Owned700/600 journal required')
        if p==JOURNAL:continue
        if not p.is_file() or p.name not in allowed or p.parent!=JOURNAL:raise ValueError('Unexpected journal entry')
        files[p.name]={'bytes':p.stat().st_size}
        if hashes:files[p.name]['sha256']=sha(p)
    logical=sum(p.stat().st_size for p in paths);allocated=sum(p.stat().st_blocks*512 for p in paths)
    if max(logical,allocated)>LIMITS['private_journal_bytes']:raise ValueError('Journal logical/allocated cap')
    return {'files':files,'logical_bytes':logical,'allocated_bytes':allocated}


def worker(path,expected):
    plan=json.loads(path.read_text());require_plan(plan)
    if sha(path)!=expected:raise ValueError('Protocol digest changed')
    authenticate(plan)
    if JOURNAL.exists() or JOURNAL.is_symlink():raise ValueError('Fresh private journal required')
    if not JOB.is_dir() or (JOB/'summary.json').exists():raise ValueError('Fresh supervised job required')
    os.umask(0o077);os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(180,180))
    JOURNAL.mkdir(mode=0o700)
    p=plan['profile'];order=['time']+p['species']+p['assignments']+p['reactions']
    metadata={'schema':'upr_full_journal_v2','protocol_sha256':expected,'source_sha256':SOURCE_SHA,
        'grid':GRID,'columns':order,'runs':RUNS,'normal_shape':[101,101],'normal_dtype':'float64',
        'coordinates':'Original source amount/rate coordinates; no physical conversion'}
    body=(json.dumps(metadata,separators=(',',':'))+'\n').encode()
    if len(body)>LIMITS['metadata_bytes']:raise ValueError('Metadata cap')
    with (JOURNAL/'metadata.json').open('xb') as stream:stream.write(body)
    report={'schema':'upr_engineering_result_v2','passed':False,'protocol_sha256':expected,'completed_runs':[],
        'checks':{},'convergence':{},'observed_returns':{},'failure':None,'scope':'Source-coordinate engineering and sampled-domain checks only; not published reproduction, physical calibration, continuous invariance or experimental validation.'}
    started=time.monotonic();records={};engine=None
    try:
        import roadrunner
        report['runtime']={'RoadRunner_version':version('libroadrunner'),'numpy_version':np.__version__,
            'RoadRunner_origin':roadrunner.__file__,'numpy_origin':np.__file__}
        for case in CASES:
            for tolerance in ['standard','tight']:
                name=case['name']+'_'+tolerance;report['active_run']=name;print('Starting '+name,flush=True)
                engine=roadrunner.RoadRunner(SOURCE.read_text());engine.resetAll()
                engine['extATT']=case['extATT'];engine['switch']=case['switch']
                if set(engine.model.getFloatingSpeciesIds())!=set(p['species']) or set(engine.model.getReactionIds())!=set(p['reactions']):raise ValueError('Native identity mismatch')
                if not np.array_equal(np.asarray(engine.model.getFloatingSpeciesAmounts()),np.zeros(27)):raise ValueError('Native zero initializer changed')
                for n,v in p['parameters'].items():
                    if float(engine[n])!=float(case.get(n,v)):raise ValueError('Native constant changed: '+n)
                engine.setIntegrator('cvode');integrator=engine.integrator
                integrator.stiff=True;integrator.variable_step_size=False
                integrator.relative_tolerance=CRITERIA[tolerance+'_rtol'];integrator.absolute_tolerance=CRITERIA[tolerance+'_atol']
                integrator.maximum_num_steps=CRITERIA['maximum_num_steps']
                raw=np.asarray(engine.simulate(0,100,101,selections=order))
                # Every returned numeric value is durable before any numerical check.
                report['observed_returns'][name]=save_raw(JOURNAL/(name+'.npy'),raw)
                journal_inventory(False)
                x=returned_values(raw,GRID,100)
                if not np.array_equal(x[0,:27],np.zeros(27)):raise ValueError('Returned initial amounts changed')
                report['checks'][name]=assess(x,p);records[name]=x.copy();report['completed_runs'].append(name)
                del engine;engine=None;gc.collect()
                if not report['checks'][name]['passed']:raise ValueError('Sampled engineering/domain criterion failed: '+name)
            a,b=[records[case['name']+'_'+t] for t in ['standard','tight']]
            report['convergence'][case['name']]=compare(a,b,p)
            if not report['convergence'][case['name']]['passed']:raise ValueError('Tolerance convergence failed: '+case['name'])
        report['passed']=True
    except Exception as error:report['failure']={'type':type(error).__name__,'message':str(error)}
    finally:
        if engine is not None:del engine;gc.collect()
        report['elapsed_seconds']=time.monotonic()-started
        try:report['journal']=journal_inventory()
        except Exception as error:report.update(passed=False,journal_inventory_failure=str(error))
        try:
            authenticate(plan)
            if sha(path)!=expected:raise ValueError('Protocol changed after execution')
            report['all_pins_unchanged_after']=True
        except Exception as error:report.update(passed=False,integrity_failure=str(error))
        body=(json.dumps(json_safe(report),separators=(',',':'),allow_nan=False)+'\n').encode()
        if len(body)>65536:raise ValueError('Summary cap; raw journal remains preserved')
        with (JOB/'summary.json').open('xb') as stream:stream.write(body)
    print(json.dumps({'passed':report['passed'],'summary_sha256':sha(JOB/'summary.json')}),flush=True)
    return int(not report['passed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run');parser.add_argument('--sha256');args=parser.parse_args()
    if not args.run or not args.sha256:parser.error('Exact frozen --run/--sha256 required')
    raise SystemExit(worker(Path(args.run),args.sha256))
