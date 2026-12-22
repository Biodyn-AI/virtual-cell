#!/usr/bin/env python3
"""External owned-process guard for one inert recovery, never runtime activation."""
import argparse
import json
import os
from pathlib import Path
import resource
import sys

from recover_ampk_runtime import ROOT, CACHE, RUNTIME, GIB, MIB, authenticate, digest, read, require_fresh, require_plan, resources, write_json
from supervise_lm_payloads import owned_descendants, supervised


def phase_forecast(root, files, future_allowances):
    """Existing receipts replace their prospective allowance, never double charge."""
    if not set(future_allowances)<=set(files):raise ValueError('Forecast path absent from explicit phase scope')
    actual=sum((root/name).stat().st_size for name in files if (root/name).is_file())
    remaining=sum(cap for name,cap in future_allowances.items() if not (root/name).exists())
    return actual,actual+remaining


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',required=True);parser.add_argument('--sha256',required=True)
    parser.add_argument('--root-review',required=True);parser.add_argument('--root-review-sha256',required=True)
    parser.add_argument('--peer-review',required=True);parser.add_argument('--peer-review-sha256',required=True)
    args=parser.parse_args(); plan=read(args.protocol)
    require_plan(plan,digest(args.protocol),args.sha256);authenticate(plan)
    approvals={args.root_review:args.root_review_sha256,args.peer_review:args.peer_review_sha256}
    for name,expected in approvals.items():
        if digest(ROOT/name)!=expected:raise ValueError('Exact review digest required')
    if resource.getrlimit(resource.RLIMIT_CORE)!=(0,0):raise ValueError('Shell must set ulimit-c0')
    os.umask(0o077);os.sched_setaffinity(0,{0})
    prefix='runs/ampk_runtime_recovery_v1'
    launch=ROOT/(prefix+'_launch.json');log=ROOT/(prefix+'.log');output=ROOT/(prefix+'_exit.json')
    require_fresh([RUNTIME,ROOT/plan['run_directory'],launch,log,output])
    phase=set(plan['durable_phase_files'])|set(approvals)
    # Scope explicitly includes source/runtime recovery plus incident diagnostics;
    # interpreter caches remain counted in the global project scan.
    def phase_bytes():
        return sum((ROOT/name).stat().st_size for name in phase if (ROOT/name).is_file())
    if phase_forecast(ROOT,phase,plan['future_file_allowance_bytes'])[1]>256*1024:
        raise ValueError('Complete recovery phase forecast exceeds256KiB')
    peak=[0];last=[-1.0]
    def probe():
        import time
        rss=0
        for pid in [os.getpid()]+[row['pid'] for row in owned_descendants()]:
            try:rss+=int((Path('/proc')/str(pid)/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (FileNotFoundError,ProcessLookupError):pass
        peak[0]=max(peak[0],rss)
        if rss>512*MIB:raise RuntimeError('Aggregate owned RSS exceeds512MiB')
        now=time.monotonic()
        if now-last[0]>.5:
            resources()
            if phase_bytes()+8192>256*1024:raise RuntimeError('Complete durable recovery cap')
            if digest(args.protocol)!=args.sha256:raise RuntimeError('Protocol changed')
            for name,expected in approvals.items():
                if digest(ROOT/name)!=expected:raise RuntimeError('Approval changed')
            last[0]=now
    flags=['-S','-B','-X','pycache_prefix='+str(CACHE/'not_used_pycache')]
    # Flags before BOTH Python startups: no site/.pth or bytecode activation.
    command=['/usr/bin/timeout','--signal=TERM','--kill-after=5s','300s',sys.executable,
        *flags,str(ROOT/'scripts/run_python.py'),*flags,str(ROOT/'scripts/recover_ampk_runtime.py'),
        '--run',args.protocol,'--sha256',args.sha256,
        '--root-review',args.root_review,'--root-review-sha256',args.root_review_sha256,
        '--peer-review',args.peer_review,'--peer-review-sha256',args.peer_review_sha256]
    probe()
    write_json(launch,{'command':command,'pid':os.getpid(),'protocol_sha256':args.sha256,
        'approval_sha256':approvals,'input_sha256':plan['input_sha256'],
        'core_limits':[0,0],'CPU_affinity':[0],'resources_before':resources(),
        'phase_bytes_before':phase_bytes(),'phase_forecast_before':phase_forecast(ROOT,phase,plan['future_file_allowance_bytes'])[1],
        'child_wall_seconds':300,'whole_shell_wall_seconds':330},12288)
    try:
        result=supervised(command,log,wall_seconds=300,grace_seconds=5,probe=probe,log_cap=4096)
    except Exception as error:
        result={'passed':False,'supervisor_error':type(error).__name__+': '+str(error)}
    try:
        authenticate(plan)
        # The watchdog's repeated branch is throttled; final integrity is not.
        if digest(args.protocol)!=args.sha256:raise ValueError('Final protocol digest changed')
        for name,expected in approvals.items():
            if digest(ROOT/name)!=expected:raise ValueError('Final approval digest changed')
        probe()
        summary=ROOT/plan['run_directory']/'summary.json'
        if read(summary)['passed'] is not True:raise ValueError('Recovery summary did not pass')
        result.update({'pins_unchanged_after':True,'summary_sha256':digest(summary),'resources_after':resources()})
    except Exception as error:
        result.update({'passed':False,'integrity_error':type(error).__name__+': '+str(error)})
    result.update({'protocol_sha256':args.sha256,'approval_sha256':approvals,
        'launch_sha256':digest(launch),'core_limits':[0,0],'aggregate_RSS_peak_bytes':peak[0],
        'durable_phase_bytes_before_exit':phase_bytes(),'candidate_import_install_activation_or_model_call':False})
    write_json(output,result,8192)
    print(json.dumps({'passed':result['passed'],'exit_sha256':digest(output)}))
    return int(not result['passed'])


if __name__=='__main__':raise SystemExit(main())
