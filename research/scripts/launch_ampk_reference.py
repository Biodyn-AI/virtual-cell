#!/usr/bin/env python3
"""Owned-process limits for one source-coordinate AMPK reference."""
import argparse
import json
import os
from pathlib import Path
import resource
import shutil
import stat
import sys
import time

from run_ampk_reference import ROOT,CACHE,PRIVATE,authenticate,read,require_reference,sha
from supervise_lm_payloads import owned_descendants,supervised

MIB=1024**2;GIB=1024**3
CODE_FILES=['scripts/run_ampk_reference.py','scripts/launch_ampk_reference.py','scripts/run_ampk_reference.sh',
    'code_history/ampk_reference_prelaunch_diagnostics_v1.zip',
    'results/ampk_reference_prelaunch_revision_v1.json',
    'src/vhcell/ampk_reference.py','src/vhcell/ampk_reference_validation.py',
    'tests/test_ampk_reference.py','tests/test_ampk_reference_validation.py','tests/test_ampk_reference_worker.py',
    'docs/AMPK_SOURCE_COORDINATE_REFERENCE.md','models/ampk_reference_draft_v1.json','models/ampk_reference_v1.json',
    'results/ampk_reference_static_profile_v1.json','results/ampk_reference_pure_tests_v1.log',
    'code_history/review_ampk_reference_v1_root.py','results/ampk_reference_root_review_v1.json',
    'code_history/review_ampk_reference_v1_metabolism.py','results/ampk_reference_prelaunch_independent_review_v1.json',
    'code_history/review_ampk_reference_saved_v1_metabolism.py','results/ampk_reference_saved_independent_review_v1.json',
    'runs/ampk_reference_v1/summary.json','runs/ampk_reference_v1_launch.json','runs/ampk_reference_v1_exit.json',
    'runs/ampk_reference_v1.log','runs/ampk_reference_v1_supervisor.log','results/ampk_reference_preservation_v1.json']


def usage(path):
    if not path.exists():return 0,0
    logical=0;allocated=0
    for item in [path]+list(path.rglob('*')):
        info=item.lstat()
        if (info.st_uid!=os.getuid() or not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode))
                or stat.S_IMODE(info.st_mode)!=(0o700 if item.is_dir() else 0o600)):
            raise ValueError('Owned private regular0600/directory0700 paths without links required')
        allocated+=info.st_blocks*512
        if item.is_file():logical+=info.st_size
    return logical,allocated


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['protocol','sha256','root-review','root-review-sha256','peer-review','peer-review-sha256']:
        parser.add_argument('--'+name,required=True)
    args=parser.parse_args();plan=read(args.protocol);require_reference(plan,sha(args.protocol),args.sha256)
    approvals={args.root_review:args.root_review_sha256,args.peer_review:args.peer_review_sha256}
    for name,digest in approvals.items():
        if sha(ROOT/name)!=digest:raise ValueError('Exact independent reviews required')
    if resource.getrlimit(resource.RLIMIT_CORE)!=(0,0):raise ValueError('Core0 required before controller')
    os.umask(0o077);os.sched_setaffinity(0,{0});authenticate(plan)
    prefix='runs/ampk_reference_v1';launch=ROOT/(prefix+'_launch.json');log=ROOT/(prefix+'.log');exit_file=ROOT/(prefix+'_exit.json')
    fresh=[PRIVATE,ROOT/plan['run_directory'],launch,log,exit_file,CACHE/'reference_bootstrap_not_used']
    if any(p.exists() or p.is_symlink() for p in fresh):raise ValueError('Fresh once-only paths required')
    raw_paths=[ROOT/plan['run_directory']/(n+'.npz') for n in ['standard','tight']]
    def phase_bytes():return sum((ROOT/n).stat().st_size for n in CODE_FILES if (ROOT/n).is_file())
    peak=[0];last=[-1.0];snapshot=[{}]
    def probe():
        rss=0
        for pid in [os.getpid()]+[p['pid'] for p in owned_descendants()]:
            try:rss+=int((Path('/proc')/str(pid)/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (FileNotFoundError,ProcessLookupError):pass
        peak[0]=max(peak[0],rss)
        if rss>2*GIB:raise RuntimeError('Aggregate RSS2GiB limit')
        now=time.monotonic()
        if now-last[0]>.5:
            memory=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
            logical,allocated=usage(CACHE);private_logical,private_allocated=usage(PRIVATE)
            code=phase_bytes();raw=sum(p.stat().st_size for p in raw_paths if p.exists())
            project=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
            remaining_project=(256*1024-code)+(256*1024-raw)
            free=shutil.disk_usage(ROOT).free
            if (memory<6*GIB or max(logical,allocated)>512*MIB or max(private_logical,private_allocated)>4*MIB
                    or code>256*1024 or raw>256*1024 or project+3*MIB+remaining_project>=GIB
                    or free-(512*MIB-allocated)-3*MIB<=GIB):
                raise RuntimeError('Registered memory/cache/project/rootfree/code/raw limit')
            if sha(args.protocol)!=args.sha256:raise RuntimeError('Protocol changed')
            for name,digest in approvals.items():
                if sha(ROOT/name)!=digest:raise RuntimeError('Approval changed')
            snapshot[0]={'MemAvailable_bytes':memory,'root_free_bytes':free,'project_path_visible_bytes':project,
                'cache_logical_bytes':logical,'cache_allocated_bytes':allocated,
                'private_logical_bytes':private_logical,'private_allocated_bytes':private_allocated,
                'code_phase_bytes':code,'durable_raw_bytes':raw,'remaining_project_reservation_bytes':remaining_project}
            last[0]=now
    flags=['-S','-B','-X','pycache_prefix='+str(CACHE/'reference_bootstrap_not_used')]
    command=['/usr/bin/timeout','--signal=TERM','--kill-after=5s','210s',sys.executable,*flags,
        str(ROOT/'scripts/run_python.py'),*flags,str(ROOT/'scripts/run_ampk_reference.py'),
        '--run',args.protocol,'--sha256',args.sha256,
        '--root-review',args.root_review,'--root-review-sha256',args.root_review_sha256,
        '--peer-review',args.peer_review,'--peer-review-sha256',args.peer_review_sha256]
    probe()
    record={'command':command,'controller_pid':os.getpid(),'protocol_sha256':args.sha256,
        'approval_sha256':approvals,'core_limits':[0,0],'CPU_affinity':[0],'resources_before':snapshot[0],
        'input_sha256':plan['input_sha256'],'code_phase_files':CODE_FILES,
        'child_wall_seconds':210,'whole_shell_wall_seconds':240,'raw_export_within_child':True}
    with launch.open('x') as stream:json.dump(record,stream,indent=2);stream.write('\n')
    try:result=supervised(command,log,wall_seconds=210,grace_seconds=5,probe=probe,log_cap=4096)
    except Exception as error:result={'passed':False,'supervisor_error':type(error).__name__+': '+str(error)}
    try:
        authenticate(plan)
        if sha(args.protocol)!=args.sha256:raise ValueError('Final protocol changed')
        for name,digest in approvals.items():
            if sha(ROOT/name)!=digest:raise ValueError('Final approval changed')
        last[0]=-1.;probe();summary=ROOT/plan['run_directory']/'summary.json'
        if read(summary).get('passed') is not True:raise ValueError('Numerical criteria did not pass')
        result.update({'all_pins_unchanged_after':True,'summary_sha256':sha(summary)})
    except Exception as error:result.update({'passed':False,'integrity_or_assessment_error':str(error)})
    result.update({'protocol_sha256':args.sha256,'approval_sha256':approvals,'launch_sha256':sha(launch),
        'resources_after':snapshot[0],'aggregate_RSS_peak_bytes':peak[0],'core_limits':[0,0]})
    body=(json.dumps(result,indent=2,allow_nan=False)+'\n').encode()
    if len(body)>8192 or phase_bytes()+len(body)>256*1024:raise ValueError('Compact code-phase exit cap')
    with exit_file.open('xb') as stream:stream.write(body)
    print(json.dumps({'passed':result['passed'],'exit_sha256':sha(exit_file)}))
    return int(not result['passed'])


if __name__=='__main__':raise SystemExit(main())
