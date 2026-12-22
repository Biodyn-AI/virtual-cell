"""Owned-process envelope only; a separately frozen plan gates all LP calls."""
import argparse
import json
import os
from pathlib import Path
import re
import resource
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_three_gene_resources import ROOT,OUT,JOURNAL,LIMITS,CODE_FILES,input_path,read,digest,require_plan,verify,resources
from supervise_lm_payloads import supervised,owned_descendants

APPROVALS=('results/three_gene_resource_root_review_v1.json','results/three_gene_resource_peer_review_v1.json')


def worker_command(python,protocol,sha):
    return [python,'-B',str(ROOT/'scripts/run_python.py'),'-B',str(ROOT/'scripts/run_three_gene_resources.py'),
            '--run',str(protocol),'--sha256',sha]


def validate_approvals(approvals):
    if set(approvals)!=set(APPROVALS) or any(not re.fullmatch('[0-9a-f]{64}',h) for h in approvals.values()):
        raise ValueError('Two distinct exact root/peer approval pins required')


def receipt_bytes(record):
    body=(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n').encode()
    if len(body)>4096:raise ValueError('Outer receipt4KiB cap')
    return body


def launch(protocol,expected,approvals):
    plan=read(protocol);require_plan(plan);validate_approvals(approvals)
    if digest(protocol)!=expected or resource.getrlimit(resource.RLIMIT_CORE)!=(0,0):
        raise ValueError('Exact frozen protocol and inherited core0 required')
    verify(plan['input_sha256']);verify(approvals)
    if any(read(input_path(n)).get('passed') is not True for n in approvals):raise ValueError('Both reviews must pass')
    os.umask(0o077);os.sched_setaffinity(0,{0})
    resources(plan,prelaunch=True)
    record=ROOT/'runs/three_gene_resources_v1_launch.json'
    log=ROOT/'runs/three_gene_resources_v1.log';exit_path=ROOT/'runs/three_gene_resources_v1_exit.json'
    if any(p.exists() or p.is_symlink() for p in [ROOT/OUT,JOURNAL,record,log,exit_path]):
        raise ValueError('Fresh once-only output and journal paths required')
    last=-1.;peak=0;snapshot={}
    def probe():
        nonlocal last,peak,snapshot
        rss=0
        for pid in [os.getpid(),*[p['pid'] for p in owned_descendants()]]:
            try:rss+=int((Path('/proc')/str(pid)/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (FileNotFoundError,ProcessLookupError):pass
        peak=max(peak,rss)
        if rss>LIMITS['RSS_bytes']:raise RuntimeError('Registered aggregate owned RSS cap')
        if time.monotonic()-last<.5:return
        if digest(protocol)!=expected:raise ValueError('Protocol changed during job')
        verify(approvals);snapshot=resources(plan);last=time.monotonic()
    probe();command=worker_command(sys.executable,protocol,expected)
    launch_record={'command':command,'protocol_sha256':expected,'approval_sha256':approvals,
        'limits':LIMITS,'CPU_scope':'600s worker CPU; whole invocation900s wall via shell, child870s watchdog.',
        'resources_before':snapshot,'launcher_sha256':digest(__file__),
        'watchdog_sha256':digest(ROOT/'scripts/supervise_lm_payloads.py')}
    body=receipt_bytes(launch_record);resources(plan,len(body))
    with record.open('xb') as stream:stream.write(body)
    try:result=supervised(command,log,wall_seconds=LIMITS['child_wall_seconds'],grace_seconds=5,probe=probe,log_cap=4096)
    except Exception as error:result={'passed':False,'supervision_error':type(error).__name__+': '+str(error)}
    try:
        verify(plan['input_sha256']);verify(approvals)
        if digest(protocol)!=expected:raise ValueError('Final protocol changed')
        last=-1.;probe();summary=ROOT/OUT/'summary.json'
        if read(summary).get('passed') is not True:raise ValueError('Worker admission failed')
        result.update(all_pins_unchanged_after=True,summary_sha256=digest(summary))
    except Exception as error:result.update(passed=False,final_integrity_or_assessment_error=str(error))
    result.update(protocol_sha256=expected,launch_sha256=digest(record),approval_sha256=approvals,
        aggregate_RSS_peak_bytes=peak,resources_after=snapshot,core_limits=[0,0])
    body=receipt_bytes(result);resources(plan,len(body))
    with exit_path.open('xb') as stream:stream.write(body)
    print(json.dumps({'passed':result['passed'],'exit_sha256':digest(exit_path)}),flush=True)
    return int(not result['passed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--protocol',required=True);parser.add_argument('--sha256',required=True)
    for n in ['root-review','root-sha256','peer-review','peer-sha256']:parser.add_argument('--'+n,required=True)
    args=parser.parse_args()
    raise SystemExit(launch(input_path(args.protocol),args.sha256,{args.root_review:args.root_sha256,args.peer_review:args.peer_sha256}))
