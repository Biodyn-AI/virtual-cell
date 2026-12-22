"""External RSS/RAM guard around one frozen source-coordinate RBC job."""
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
PRIVATE=Path('/run/user/1000/vhcell-rbc-source-xuruoe30')
PREFIX=ROOT/'runs/rbc_ma_reference_v2'
PROTOCOL='models/rbc_ma_reference_protocol_v2.json'
PROTOCOL_SHA='ea88e278bff4f82d845a4184b0c1750bff789667e5f7cb52b7b61d1fc5539f45'
SUPERVISOR='scripts/supervise_lm_payloads.py'
SUPERVISOR_SHA='2aea1271da05b53ce41f650bdd119052041448466da5b7238a1488868e96009d'
REVIEW='results/rbc_ma_independent_prelaunch_review_v2.json'
REVIEW_SHA='59e6a8a696342d27fd48d92d4238b23a23d07e8ab525bef0e61db804af282420'
RAM_FLOOR=6*1024**3
RSS_CAP=2*1024**3


def mem_available(path=Path('/proc/meminfo')):
    row=next((line.split() for line in path.read_text().splitlines() if line.startswith('MemAvailable:')),None)
    if row is None or len(row)!=3 or row[2]!='kB' or int(row[1])<0:raise ValueError('Valid kernel MemAvailable required')
    return int(row[1])*1024


def aggregate_rss(pids,*,proc=Path('/proc'),page_size=None):
    page_size=os.sysconf('SC_PAGE_SIZE') if page_size is None else page_size
    total=0
    for pid in set(pids):
        try:pages=int((proc/str(pid)/'statm').read_text().split()[1])
        except (FileNotFoundError,ProcessLookupError):continue
        if pages<0:raise ValueError('Nonnegative resident pages required')
        total+=pages*page_size
    return total


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def authenticate(pins):
    for name,expected in pins.items():
        path=Path(name) if Path(name).is_absolute() else ROOT/name
        if path.is_symlink() or sha(path)!=expected:raise ValueError('Registered input changed: '+name)


def output_files():
    files=[]
    for path in ROOT.glob('runs/rbc_ma_reference_v2*'):
        files.extend([path] if path.is_file() else [p for p in path.rglob('*') if p.is_file()])
    return files


def write(path,value):
    with path.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def main():
    os.chdir(ROOT);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    if any(p!=Path(str(PREFIX)+'.supervisor.log') or p.stat().st_size for p in output_files()):raise ValueError('Fresh run and launch paths required')
    initial_pins={PROTOCOL:PROTOCOL_SHA,SUPERVISOR:SUPERVISOR_SHA,REVIEW:REVIEW_SHA}
    authenticate(initial_pins);plan=json.loads((ROOT/PROTOCOL).read_text())
    pins={**initial_pins,**plan['input_sha256'],str(Path(__file__).resolve().relative_to(ROOT)):sha(Path(__file__)),
          'tests/test_rbc_ma_launcher_v2.py':sha(ROOT/'tests/test_rbc_ma_launcher_v2.py')}
    authenticate(pins)
    spec=importlib.util.spec_from_file_location('reviewed_external_watchdog',ROOT/SUPERVISOR)
    watchdog=importlib.util.module_from_spec(spec);spec.loader.exec_module(watchdog)
    command=[str(ROOT/'.venv/bin/python'),str(ROOT/'scripts/run_python.py'),str(ROOT/'scripts/run_rbc_ma_reference_v2.py'),
        'run','--protocol',PROTOCOL,'--protocol-sha',PROTOCOL_SHA,'--output','runs/rbc_ma_reference_v2']
    observed={'minimum_MemAvailable_bytes':None,'maximum_own_tree_RSS_bytes':0};last=[0.0];process_recorded=[False]
    def probe():
        available=mem_available();rss=aggregate_rss([os.getpid()]+[info['pid'] for info in watchdog.owned_descendants()])
        observed['minimum_MemAvailable_bytes']=available if observed['minimum_MemAvailable_bytes'] is None else min(available,observed['minimum_MemAvailable_bytes'])
        observed['maximum_own_tree_RSS_bytes']=max(rss,observed['maximum_own_tree_RSS_bytes'])
        if available<RAM_FLOOR or rss>RSS_CAP:raise RuntimeError('Supplemental external RAM/RSS guard')
        if not process_recorded[0]:
            children=[x for x in watchdog.owned_descendants() if x['ppid']==os.getpid()]
            if children:
                write(Path(str(PREFIX)+'.process.json'),{'launcher_pid':os.getpid(),'controller_processes':children});process_recorded[0]=True
        if time.monotonic()-last[0]>.5:
            authenticate(pins)
            total=sum(p.stat().st_size for p in output_files())
            private=sum(p.stat().st_size for p in PRIVATE.rglob('*') if p.is_file())
            visible=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
            phase=json.loads((ROOT/'results/resource_budget_phase_v4.json').read_text())
            if total>plan['limits']['maximum_durable_job_bytes']-16384 or private>16*1024**2 or visible+phase['reserved_future_output_bytes']>=1024**3 or shutil.disk_usage(ROOT).free<1024**3:
                raise RuntimeError('External durable/private/project/free-space guard')
            last[0]=time.monotonic()
    probe()
    write(Path(str(PREFIX)+'.launch_manifest.json'),{'created_utc':datetime.now(timezone.utc).isoformat(),'launcher_pid':os.getpid(),
        'authenticated_input_sha256':pins,'command_argv':command,'cwd':str(ROOT),'limits':plan['limits'],
        'supplemental_minimum_MemAvailable_bytes':RAM_FLOOR,'supplemental_aggregate_own_RSS_cap_bytes':RSS_CAP,
        'watchdog_reused_unchanged':SUPERVISOR,'physical_units_inferred':False})
    try:receipt=watchdog.supervised(command,Path(str(PREFIX)+'.launch.log'),wall_seconds=120,grace_seconds=5,probe=probe,log_cap=16384)
    except BaseException as error:receipt={'passed':False,'supervisor_error':type(error).__name__+': '+str(error)}
    try:authenticate(pins);receipt['all_source_protocol_approval_pins_unchanged_after']=True
    except Exception as error:receipt.update({'passed':False,'pin_integrity_error':str(error)})
    summary=PREFIX/'summary.json'
    if receipt.get('passed') and (not summary.is_file() or json.loads(summary.read_text()).get('passed') is not True):receipt.update({'passed':False,'missing_accepted_summary':True})
    receipt.update({'protocol_sha256':PROTOCOL_SHA,'supplemental_resources_observed':observed,
        'artifact_sha256_before_exit':{str(p.relative_to(ROOT)):sha(p) for p in output_files()},
        'pre_exit_durable_job_bytes':sum(p.stat().st_size for p in output_files()),'physical_units_inferred':False})
    write(Path(str(PREFIX)+'.exit.json'),receipt)
    if sum(p.stat().st_size for p in output_files())>128*1024:raise RuntimeError('Aggregate durable128KiB exceeded; evidence preserved')
    print(json.dumps({'passed':receipt['passed'],'exit_receipt_sha256':sha(Path(str(PREFIX)+'.exit.json'))}))
    if not receipt['passed']:raise SystemExit(1)


if __name__=='__main__':main()
