#!/usr/bin/env python3
"""One authorized inert-wheel stage using the existing owned-process watchdog."""
import json
import os
from pathlib import Path
import resource
import shutil
import sys

from stage_ampk_cpu_runtime import authenticate, digest, read, require_protocol
from supervise_lm_payloads import owned_descendants, supervised

ROOT=Path('/home/ubuntu/virtual-human-cell')
PROTOCOL=ROOT/'models/ampk_cpu_runtime_stage_v1.json'
PLAN_SHA='f1826df51ceb80b7eb725941f2cbea52139a6729deb70c23699be592615d018d'
REVIEW=ROOT/'results/ampk_cpu_stage_root_review_v2.json'
REVIEW_SHA='6bc48a3affe2a5850214fb7da2534730b56796e62ff0ebba1d1482e4992e6cb5'
WATCHDOG_SHA='2aea1271da05b53ce41f650bdd119052041448466da5b7238a1488868e96009d'


def main():
    os.umask(0o077)
    if resource.getrlimit(resource.RLIMIT_CORE)!=(0,0):
        raise ValueError('Launch shell must set ulimit-c0 before this controller')
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    plan=read(PROTOCOL);require_protocol(plan,digest(PROTOCOL),PLAN_SHA)
    if digest(REVIEW)!=REVIEW_SHA or digest(ROOT/'scripts/supervise_lm_payloads.py')!=WATCHDOG_SHA:
        raise ValueError('Root approval/watchdog changed')
    authenticate(plan)
    launch=ROOT/'runs/ampk_cpu_stage_v1_launch.json'
    log=ROOT/'runs/ampk_cpu_stage_v1.log'
    output=ROOT/'runs/ampk_cpu_stage_v1_exit.json'
    if any(path.exists() for path in [launch,log,output,ROOT/plan['run_directory']]):
        raise ValueError('Fresh once-only stage paths required')
    budget=read(ROOT/'results/ampk_cpu_stage_budget_v4.json')
    stage_files=list(budget['existing_files'])+[
        'results/ampk_cpu_stage_budget_v4.json','results/ampk_cpu_stage_root_review_v2.json',
        'code_history/review_ampk_stage_v2_root.py','models/ampk_cpu_runtime_stage_v1.json',
        'scripts/launch_ampk_cpu_stage_v1.py','runs/ampk_cpu_stage_v1_launch.json',
        'runs/ampk_cpu_stage_v1.log','runs/ampk_cpu_stage_v1_exit.json',
        'runs/ampk_cpu_stage_supervisor_v1.log',plan['run_directory']+'/summary.json']
    def durable_bytes():
        return sum((ROOT/name).stat().st_size for name in stage_files if (ROOT/name).exists())
    if durable_bytes()+24576+4096+8192+4096+4096>131072:
        raise ValueError('Worst-case stage code/history/summary/log/exit allowance')
    peak=[0]
    def probe():
        mem=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
        rss=0
        for pid in [os.getpid()]+[row['pid'] for row in owned_descendants()]:
            try:rss+=int((Path('/proc')/str(pid)/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (FileNotFoundError,ProcessLookupError):pass
        peak[0]=max(peak[0],rss)
        if mem<6*1024**3 or rss>512*1024**2 or min(shutil.disk_usage(ROOT).free,shutil.disk_usage('/run/user/1000').free)<1024**3:
            raise RuntimeError('Outer RAM/RSS/filesystem/tmpfs floor')
        if digest(PROTOCOL)!=PLAN_SHA or digest(REVIEW)!=REVIEW_SHA or durable_bytes()+8192>131072:
            raise RuntimeError('Outer pin/durable allowance guard')
    def resources():
        return {'root_free':shutil.disk_usage(ROOT).free,'tmpfs_free':shutil.disk_usage('/run/user/1000').free,
                'durable_stage_bytes':durable_bytes()}
    command=['/usr/bin/timeout','--signal=TERM','--kill-after=5s','300s',sys.executable,
        str(ROOT/'scripts/run_python.py'),str(ROOT/'scripts/stage_ampk_cpu_runtime.py'),
        '--run',str(PROTOCOL),'--sha256',PLAN_SHA,'--review',str(REVIEW),'--review-sha256',REVIEW_SHA]
    probe()
    record={'pid':os.getpid(),'command':command,'core_limits':list(resource.getrlimit(resource.RLIMIT_CORE)),
        'protocol_sha256':PLAN_SHA,'root_review_sha256':REVIEW_SHA,
        'launcher_sha256':digest(__file__),'watchdog_sha256':WATCHDOG_SHA,
        'input_sha256':plan['input_sha256'],'resources_before':resources()}
    body=(json.dumps(record,separators=(',',':'))+'\n').encode()
    if len(body)>4096:raise ValueError('Compact launch record cap')
    launch.write_bytes(body)
    try:
        result=supervised(command,log,wall_seconds=300,grace_seconds=5,probe=probe,log_cap=4096)
    except Exception as error:
        result={'passed':False,'supervisor_error':type(error).__name__+': '+str(error)}
    try:
        authenticate(plan);probe()
        result['pins_unchanged_after']=True
        summary=ROOT/plan['run_directory']/'summary.json'
        assessment=read(summary)
        if not assessment['passed'] or len(assessment['artifacts'])!=10 or assessment['received_bytes']!=98275747:
            raise ValueError('Controller did not complete exact ten-wheel stage')
        result['summary_sha256']=digest(summary)
    except Exception as error:
        result.update({'passed':False,'integrity_error':type(error).__name__+': '+str(error)})
    result.update({'core_limits':list(resource.getrlimit(resource.RLIMIT_CORE)),
        'protocol_sha256':PLAN_SHA,'root_review_sha256':REVIEW_SHA,'launch_sha256':digest(launch),
        'launcher_sha256':digest(__file__),'watchdog_sha256':WATCHDOG_SHA,
        'aggregate_RSS_peak_bytes':peak[0],'resources_after':resources(),
        'candidate_import_install_activation_or_model_call':False})
    body=(json.dumps(result,indent=2)+'\n').encode()
    if len(body)>8192 or durable_bytes()+len(body)>131072:
        raise RuntimeError('Compact outer exit allowance')
    output.write_bytes(body)
    return int(not result['passed'])


if __name__=='__main__':raise SystemExit(main())
