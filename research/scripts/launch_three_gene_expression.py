"""Use the unchanged owned-process watchdog for the registered expression job."""
import argparse
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time

from run_three_gene_expression import ROOT,require_plan,authenticate,digest
from supervise_lm_payloads import supervised,owned_descendants

CODE_FILES=('src/vhcell/three_gene_expression.py','tests/test_three_gene_expression.py','scripts/run_three_gene_expression.py',
 'tests/test_three_gene_driver.py','src/vhcell/spry2_integration.py','tests/test_spry2_integration.py',
 'code_history/three_gene_resource_only_v2.zip','code_history/three_gene_resource_only_v2_manifest.json','scripts/launch_three_gene_expression.py','docs/THREE_GENE_EXPRESSION_PLAN.md',
 'models/three_gene_expression_draft_v1.json','models/three_gene_expression_draft_v2.json','models/three_gene_expression_draft_v3.json','models/three_gene_expression_v1.json',
 'code_history/review_three_gene_expression_root_v1.py','results/three_gene_expression_root_review_v1.json',
 'code_history/review_three_gene_expression_metabolism_v1.py','results/three_gene_expression_prelaunch_review_v1.json',
 'code_history/review_three_gene_expression_saved_v1.py','results/three_gene_expression_saved_review_v1.json',
 'runs/three_gene_expression_v1_launch.json','runs/three_gene_expression_v1_exit.json','runs/three_gene_expression_v1.log',
 'runs/three_gene_expression_v1/manifest.json','runs/three_gene_expression_v1/summary.json',
 'docs/THREE_GENE_EXPRESSION_RESULT.md','results/three_gene_expression_preservation_v1.json')


def launch(protocol,expected,approvals):
    plan=json.loads(Path(protocol).read_text());require_plan(plan);authenticate(plan)
    if digest(protocol)!=expected or resource.getrlimit(resource.RLIMIT_CORE)!=(0,0):raise ValueError('Exact protocol and inherited core0 required')
    for name,sha in approvals.items():
        if digest(ROOT/name)!=sha:raise ValueError('Approval pin changed')
    os.umask(0o077);os.sched_setaffinity(0,{0})
    output=ROOT/plan['run_directory'];record=ROOT/'runs/three_gene_expression_v1_launch.json'
    log=ROOT/'runs/three_gene_expression_v1.log';exit_path=ROOT/'runs/three_gene_expression_v1_exit.json'
    if any(p.exists() or p.is_symlink() for p in [output,record,log,exit_path]):raise ValueError('Fresh once-only paths required')
    peak=0;last=-1.;snapshot={}
    def probe():
        nonlocal peak,last,snapshot
        rss=0
        for pid in [os.getpid(),*[p['pid'] for p in owned_descendants()]]:
            try:rss+=int((Path('/proc')/str(pid)/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (FileNotFoundError,ProcessLookupError):pass
        peak=max(peak,rss)
        if rss>2147483648:raise RuntimeError('Owned aggregateRSS2GiB cap')
        now=time.monotonic()
        if now-last<.5:return
        memory=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
        code=sum((ROOT/n).stat().st_size for n in CODE_FILES if (ROOT/n).is_file())
        raw=(output/'raw.npz').stat().st_size if (output/'raw.npz').is_file() else 0
        project=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file());free=shutil.disk_usage(ROOT).free
        remaining=163840-code+32768-raw
        if (code>163840 or raw>32768 or memory<6442450944 or project+1572864+remaining>=1073741824
                or free-1572864-remaining<=1073741824):raise RuntimeError('Registered code/raw/project/free/memory guard')
        if digest(protocol)!=expected:raise RuntimeError('Protocol changed during execution')
        for name,sha in approvals.items():
            if digest(ROOT/name)!=sha:raise RuntimeError('Approval changed during execution')
        snapshot=dict(code_bytes=code,raw_bytes=raw,project_bytes=project,root_free_bytes=free,MemAvailable_bytes=memory,remaining_phase_bytes=remaining)
        last=now
    command=[sys.executable,'-B',str(ROOT/'scripts/run_python.py'),'-B',str(ROOT/'scripts/run_three_gene_expression.py'),
        '--run',str(protocol),'--sha256',expected]
    probe()
    with record.open('x') as stream:json.dump({'command':command,'protocol_sha256':expected,'approval_sha256':approvals,
        'launcher_sha256':digest(__file__),'watchdog_sha256':digest(ROOT/'scripts/supervise_lm_payloads.py'),
        'core_limits':[0,0],'child_wall_seconds':270,'whole_outer_wall_seconds':300,'resources_before':snapshot,
        'durable_phase_files':CODE_FILES},stream,separators=(',',':'));stream.write('\n')
    try:result=supervised(command,log,wall_seconds=270,grace_seconds=5,probe=probe,log_cap=4096)
    except Exception as error:result={'passed':False,'supervision_error':type(error).__name__+': '+str(error)}
    try:
        authenticate(plan)
        if digest(protocol)!=expected:raise ValueError('Final protocol changed')
        for name,sha in approvals.items():
            if digest(ROOT/name)!=sha:raise ValueError('Final approval changed')
        last=-1.;probe()
        summary=output/'summary.json'
        if json.loads(summary.read_text())['passed'] is not True:raise ValueError('Worker assessment failed')
        result.update(all_pins_unchanged_after=True,summary_sha256=digest(summary),raw_sha256=digest(output/'raw.npz'))
    except Exception as error:result.update(passed=False,integrity_or_assessment_error=str(error))
    result.update(launch_sha256=digest(record),protocol_sha256=expected,approval_sha256=approvals,
        resources_after=snapshot,aggregate_RSS_peak_bytes=peak,core_limits=[0,0])
    body=(json.dumps(result,separators=(',',':'))+'\n').encode()
    current=sum((ROOT/n).stat().st_size for n in CODE_FILES if (ROOT/n).is_file())
    if len(body)>8192 or current+len(body)>163840:raise ValueError('Outer exit/source-evidence phase cap')
    with exit_path.open('xb') as stream:stream.write(body)
    print(json.dumps({'passed':result['passed'],'exit_sha256':digest(exit_path)}))
    return int(not result['passed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--protocol',required=True);parser.add_argument('--sha256',required=True)
    for name in ['root-review','root-sha256','peer-review','peer-sha256']:parser.add_argument('--'+name,required=True)
    args=parser.parse_args()
    raise SystemExit(launch(args.protocol,args.sha256,{args.root_review:args.root_sha256,args.peer_review:args.peer_sha256}))
