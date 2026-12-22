#!/usr/bin/env python3
"""Reviewed synthetic-only activation under the existing owned-child watchdog."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import stat
import sys
import tempfile
import time

from supervise_lm_payloads import supervised, owned_descendants

ROOT=Path('/home/ubuntu/virtual-human-cell')
DURABLE_PHASE_BYTES=256*1024
WATCHDOG_SHA='2aea1271da05b53ce41f650bdd119052041448466da5b7238a1488868e96009d'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block:=stream.read(65536):h.update(block)
    return h.hexdigest()


def checked_prefix(value,user_root=Path('/run/user/1000')):
    prefix=Path(value)
    if (prefix.parent!=user_root or not prefix.name.startswith('vhcell-ampk-contract-')
            or prefix.is_symlink() or not prefix.is_dir()
            or prefix.stat().st_uid!=os.getuid() or stat.S_IMODE(prefix.stat().st_mode)!=0o700):
        raise ValueError('Unexpected owned private contract prefix')
    return prefix


def private_usage(prefixes,cap):
    logical=allocated=0
    for prefix in prefixes:
        for path in [prefix,*Path(prefix).rglob('*')]:
            if path.is_symlink():raise ValueError('Unexpected link in private contract files')
            info=path.stat();allocated+=info.st_blocks*512
            if path.is_file():logical+=info.st_size
    if max(logical,allocated)>cap:raise RuntimeError('Private cache/diagnostic cap')
    return {'logical_bytes':logical,'allocated_bytes':allocated}


def phase_files_bytes(root,names):
    root=Path(root)
    if len(names)!=len(set(names)):raise ValueError('Duplicate durable artifact')
    total=0
    for name in names:
        path=root/name
        if not path.resolve().is_relative_to(root.resolve()):raise ValueError('Durable artifact escaped project')
        # Derived test caches stay in the GLOBAL project/free-space scan.
        # They are not part of the reviewed durable-artifact allowance.
        if {'__pycache__','.pytest_cache'}&set(path.relative_to(root).parts):continue
        if path.exists():total+=path.stat().st_size
    return total


def main():
    whole_started=time.monotonic()
    parser=argparse.ArgumentParser();parser.add_argument('--protocol',required=True)
    parser.add_argument('--sha256',required=True);parser.add_argument('--review',required=True)
    parser.add_argument('--review-sha256',required=True)
    parser.add_argument('--durable-manifest',required=True);parser.add_argument('--durable-manifest-sha256',required=True)
    parser.add_argument('--bootstrap-private-prefix',required=True)
    options=parser.parse_args()
    if not sys.flags.no_site or not sys.dont_write_bytecode or resource.getrlimit(resource.RLIMIT_CORE)!=(0,0):
        raise ValueError('Wrapper must start as Python-S-B with inherited core0')
    os.umask(0o077);os.sched_setaffinity(0,{0})
    protocol=Path(options.protocol).resolve();review=Path(options.review).resolve()
    if sha(protocol)!=options.sha256 or sha(review)!=options.review_sha256:
        raise ValueError('Exact final contract and separate root review required')
    durable_manifest=Path(options.durable_manifest).resolve()
    if sha(durable_manifest)!=options.durable_manifest_sha256:raise ValueError('Durable manifest changed')
    durable=json.loads(durable_manifest.read_text())
    required={'scripts/run_ampk_cpu_contract.py','src/vhcell/ampk_cpu_contract.py',
        'tests/test_ampk_cpu_contract.py','scripts/launch_ampk_cpu_contract.py',
        'tests/test_ampk_contract_outer.py','docs/AMPK_SYNTHETIC_CPU_CONTRACT.md',
        str(protocol.relative_to(ROOT)),str(review.relative_to(ROOT)),str(durable_manifest.relative_to(ROOT)),
        'runs/ampk_cpu_contract_v1/summary.json','runs/ampk_cpu_contract_v1_launch.json',
        'runs/ampk_cpu_contract_v1.log','runs/ampk_cpu_contract_v1_exit.json',
        'runs/ampk_cpu_contract_whole_exit_v1.json','runs/ampk_cpu_contract_supervisor_v1.log',
        'scripts/run_ampk_cpu_contract.sh'}
    if (durable.get('schema')!='ampk_cpu_contract_durable_scope_v1'
            or durable.get('ceiling_bytes')!=DURABLE_PHASE_BYTES or not required<=set(durable['files'])):
        raise ValueError('Explicit complete durable scope required')
    plan=json.loads(protocol.read_text())
    if (plan.get('schema')!='ampk_synthetic_cpu_contract_v1' or plan.get('status')!='FROZEN_ROOT_REVIEWED'
            or plan.get('action')!='synthetic_cpu_api_only' or plan.get('human_model_calls') is not False):
        raise ValueError('Frozen synthetic-only protocol required')
    for name,expected in plan['input_sha256'].items():
        if sha(ROOT/name)!=expected:raise ValueError('Bootstrap dependency bytes changed: '+name)
    if sha(ROOT/'scripts/supervise_lm_payloads.py')!=WATCHDOG_SHA:
        raise ValueError('Reviewed owned-process watchdog changed')
    # Set the cache prefix before importing even our own helper package. The
    # child additionally receives-Xpycache_prefix before its first import.
    outer=Path(tempfile.mkdtemp(prefix='vhcell-ampk-contract-supervisor-',dir='/run/user/1000'))
    outer.chmod(0o700);bootstrap=outer/'pycache';bootstrap.mkdir(mode=0o700)
    sys.pycache_prefix=str(bootstrap)
    from run_ampk_cpu_contract import authenticate
    authenticate(plan)
    prefix=ROOT/'runs/ampk_cpu_contract_v1'
    launch=ROOT/'runs/ampk_cpu_contract_v1_launch.json'
    log=ROOT/'runs/ampk_cpu_contract_v1.log';output=ROOT/'runs/ampk_cpu_contract_v1_exit.json'
    if any(path.exists() for path in [prefix,launch,log,output]):
        raise ValueError('Fresh once-only contract paths required')
    shell_bootstrap=checked_prefix(options.bootstrap_private_prefix)
    known=[shell_bootstrap,checked_prefix(str(outer))];peak_rss=[0];peak_private=[0];last=[-100.]
    def phase_bytes():
        return phase_files_bytes(ROOT,durable['files'])
    def resources():
        return {'root_free':shutil.disk_usage(ROOT).free,'tmpfs_free':shutil.disk_usage('/run/user/1000').free,
            'phase_durable_bytes':phase_bytes()}
    # Includes the separately written8KiB whole-wrapper exit in addition to
    #8KiB controller/launch/inner-exit,4KiB log and4KiB supervisor-log caps.
    if phase_bytes()+40960>DURABLE_PHASE_BYTES:raise RuntimeError('Contract phase plus remaining outputs cap')
    def observe(line):
        try:record=json.loads(line)
        except (ValueError,UnicodeError):return
        if 'private_contract_prefix' in record:
            private=checked_prefix(record['private_contract_prefix'])
            if private not in known:known.append(private)
    def probe():
        memory=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
        rss=0
        for pid in [os.getpid()]+[row['pid'] for row in owned_descendants()]:
            try:rss+=int((Path('/proc')/str(pid)/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (FileNotFoundError,ProcessLookupError):pass
        peak_rss[0]=max(peak_rss[0],rss)
        if memory<6*1024**3 or rss>2*1024**3 or min(shutil.disk_usage(ROOT).free,shutil.disk_usage('/run/user/1000').free)<1024**3:
            raise RuntimeError('Outer CPU-runtime memory/free-space limit')
        usage=private_usage(known,16*1024**2);peak_private[0]=max(peak_private[0],usage['allocated_bytes'])
        if (sha(protocol)!=options.sha256 or sha(review)!=options.review_sha256
                or sha(durable_manifest)!=options.durable_manifest_sha256):
            raise ValueError('Frozen protocol/root review changed')
        if time.monotonic()-last[0]>.5:
            if phase_bytes()+8192>DURABLE_PHASE_BYTES:raise RuntimeError('Contract durable phase cap')
            if sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())+3*1024**2+DURABLE_PHASE_BYTES>=1024**3:
                raise RuntimeError('Project cap including future reserve')
            last[0]=time.monotonic()
    command=['/usr/bin/timeout','--signal=TERM','--kill-after=5s','120s',sys.executable,
        '-S','-B','-X','pycache_prefix='+str(bootstrap),str(ROOT/'scripts/run_python.py'),
        '-S','-B','-X','pycache_prefix='+str(bootstrap),
        str(ROOT/'scripts/run_ampk_cpu_contract.py'),'--run',str(protocol),'--sha256',options.sha256,
        '--review',str(review),'--review-sha256',options.review_sha256]
    probe()
    launch_record={'command':command,'pid':os.getpid(),'core_limits':list(resource.getrlimit(resource.RLIMIT_CORE)),
        'launcher_sha256':sha(__file__),'watchdog_sha256':WATCHDOG_SHA,'protocol_sha256':options.sha256,
        'review_sha256':options.review_sha256,'input_sha256':plan['input_sha256'],
        'durable_manifest_sha256':options.durable_manifest_sha256,
        'child_base_environment':{'PATH':'/usr/bin:/bin','LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1'},
        'runner_environment':plan['environment'],'resources_before':resources(),
        'time_scopes':{'child_timeout_watchdog_seconds':120,
            'required_external_whole_wrapper_seconds':150,'whole_wrapper_kill_after_seconds':5,
            'pre_post_authentication_outside_child_window':True},
        'outer_private_prefix':str(outer),'no_ambient_LM_LD_LIBRARY_PATH_or_XLA_JAX_overrides':True}
    launch_record['bootstrap_private_prefix']=str(shell_bootstrap)
    body=(json.dumps(launch_record,separators=(',',':'))+'\n').encode()
    if len(body)>8192:raise RuntimeError('Compact launch record cap')
    launch.write_bytes(body)
    pre_child_seconds=time.monotonic()-whole_started
    try:
        result=supervised(command,log,wall_seconds=120,grace_seconds=5,probe=probe,observe=observe,log_cap=4096)
    except Exception as error:result={'passed':False,'supervisor_error':type(error).__name__+': '+str(error)}
    try:
        authenticate(plan);probe();result['all_pins_unchanged_after']=True
        summary=prefix/'summary.json';saved=json.loads(summary.read_text())
        if not saved['passed'] or saved['human_model_calls']!=0 or saved['source_utility_calls']!=1:
            raise ValueError('Synthetic controller did not complete the registered contract')
        result['summary_sha256']=sha(summary)
    except Exception as error:result.update({'passed':False,'exit_integrity_error':str(error)})
    result.update({'protocol_sha256':options.sha256,'review_sha256':options.review_sha256,
        'launcher_sha256':sha(__file__),'watchdog_sha256':WATCHDOG_SHA,'launch_sha256':sha(launch),
        'durable_manifest_sha256':options.durable_manifest_sha256,
        'core_limits':list(resource.getrlimit(resource.RLIMIT_CORE)),'aggregate_RSS_peak_bytes':peak_rss[0],
        'private_allocated_peak_bytes':peak_private[0],'private_prefixes':[str(path) for path in known],
        'pre_child_seconds':pre_child_seconds,
        'whole_wrapper_elapsed_before_exit_write':time.monotonic()-whole_started,
        'time_scope':'wall_seconds is child-supervision window only; whole-wrapper external150s/kill5 includes pre/post auth and receipts.',
        'resources_after':resources(),'human_model_calls':0})
    body=(json.dumps(result,indent=2)+'\n').encode()
    if len(body)>8192 or phase_bytes()+len(body)>DURABLE_PHASE_BYTES:raise RuntimeError('Compact contract exit cap')
    output.write_bytes(body)
    return int(not result['passed'])


if __name__=='__main__':raise SystemExit(main())
