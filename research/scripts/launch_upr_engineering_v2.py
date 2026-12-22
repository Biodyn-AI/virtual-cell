"""Small frozen-plan launcher using the unchanged owned-process watchdog."""
import argparse
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_upr_engineering_v2 import (ROOT,JOB,JOURNAL,RESOURCE,RESOURCE_SHA,GRID,CASES,CRITERIA,STRICT_INPUTS,
    LIMITS,INPUTS,PHASE_FILES,FIXED_HISTORY,sha,source_profile,package_pins,authenticate,require_plan,journal_inventory)
from supervise_lm_payloads import supervised,owned_descendants

APPROVALS=('results/upr_engineering_root_review_v2.json','results/upr_prelaunch_review_v2.json')
SUPERVISOR_SHA='2aea1271da05b53ce41f650bdd119052041448466da5b7238a1488868e96009d'


def phase_bytes():
    total=0
    for n in PHASE_FILES:
        p=ROOT/n
        if p.is_symlink():raise ValueError('Phase symlink forbidden')
        if p.exists():
            if not p.is_file():raise ValueError('Phase regular files required')
            total+=p.stat().st_size
    if JOB.exists() and any(str(p.relative_to(ROOT)) not in PHASE_FILES for p in JOB.rglob('*') if p.is_file()):raise ValueError('Unregistered job output')
    return total


def check_limits(code,project,free,memory,private,prelaunch=False):
    budget=json.loads((ROOT/RESOURCE).read_text())
    other=budget['remaining_phase_bytes']-budget['open_phases']['upr_engineering_reference_v2']['remaining_bytes']
    future=budget['reserved_future_output_bytes']+other+max(0,LIMITS['complete_phase_bytes']-code)
    private_future=budget['fresh_or_unused_private_reserve_bytes']-LIMITS['private_journal_bytes']+max(0,LIMITS['private_journal_bytes']-private)
    if (code>LIMITS['complete_phase_bytes'] or private>LIMITS['private_journal_bytes'] or project+future>=1073741824
            or free-future-private_future<=1073741824 or memory<LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']):
        raise ValueError('Complete phase/project/free/memory/journal guard')


def resources(prelaunch=False):
    if sha(ROOT/RESOURCE)!=RESOURCE_SHA:raise ValueError('Resource receipt changed')
    inv=journal_inventory(False);private=max(inv['logical_bytes'],inv['allocated_bytes'])
    code=phase_bytes();project=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file());free=shutil.disk_usage(ROOT).free
    memory=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    check_limits(code,project,free,memory,private,prelaunch)
    return {'phase_bytes':code,'project_bytes':project,'root_free_bytes':free,'MemAvailable_bytes':memory,'private_journal_bytes':private}


def require_approvals(approvals):
    if set(approvals)!=set(APPROVALS):raise ValueError('Exact distinct root and peer approvals required')
    for n,h in approvals.items():
        if sha(ROOT/n)!=h or json.loads((ROOT/n).read_text()).get('passed') is not True:raise ValueError('Passed authenticated approval required')


def prepare(destination):
    if destination.exists():raise ValueError('Preserve previous draft')
    plan={'schema':'upr_engineering_plan_v2','status':'DRAFT','grid':GRID,'cases':CASES,'criteria':CRITERIA,
        'history_sha256':FIXED_HISTORY,'strict_domain_inputs':list(STRICT_INPUTS),'limits':LIMITS,'profile':source_profile(),
        'input_sha256':{n:sha(Path(n) if Path(n).is_absolute() else ROOT/n) for n in INPUTS},
        'packages':package_pins(),'phase_files':list(PHASE_FILES),'run_directory':str(JOB.relative_to(ROOT)),
        'private_journal':str(JOURNAL),'root_is_sole_launcher':True,
        'scope':'Nominal source and Cartesian extATT/switch hypotheses. Newly chosen0..100 source-time engineering schedule; not published/physiological reproduction, calibration, physical currency or coupling.',
        'raw_layout':{'columns':['time']+source_profile()['species']+source_profile()['assignments']+source_profile()['reactions'],
            'normal_shape':[101,101],'normal_dtype':'float64','all_returns_before_assessment':True,
            'normal_array_payload_bytes':8*101*101*8,'maximum_metadata_bytes':65536,'private_cap_includes_directory_and_allocated_blocks':True},
        'domain_interpretation':'Literal strict nonnegative eight free aliases+EMM St/Et+fGK v/u; positive active denominators and nonnegative radicands. Generic state/free/rate floor and active-fraction tolerance separate, raw signed values retained. Sampled only; no continuous-domain/steady-state proof.',
        'integration_refinement':'Outcome-informed V2: only four integration tolerances1000x tighter; all scientific acceptance/domain/source fields and frozen helpers unchanged.',
        'source_audit_history':'Accepted static acquisition/audit/closure pins include the synthetic SWIG lifetime failure and original budget guard history; no source changes.'}
    require_plan(dict(plan,status='FROZEN'));authenticate(plan);resources()
    body=(json.dumps(plan,separators=(',',':'),allow_nan=False)+'\n').encode()
    if phase_bytes()+len(body)>LIMITS['complete_phase_bytes']:raise ValueError('Draft phase cap')
    with destination.open('xb') as stream:stream.write(body)
    print(json.dumps({'draft_sha256':sha(destination),'bytes':len(body),'native_calls':0}))


def launch(path,expected,approvals):
    plan=json.loads(path.read_text());require_plan(plan);authenticate(plan)
    def integrity():
        if sha(path)!=expected or sha(ROOT/'scripts/supervise_lm_payloads.py')!=SUPERVISOR_SHA:raise ValueError('Protocol/watchdog changed')
        require_approvals(approvals)
        for n,h in plan['input_sha256'].items():
            if sha(Path(n) if Path(n).is_absolute() else ROOT/n)!=h:raise ValueError('Pinned input changed: '+n)
    integrity()
    if resource.getrlimit(resource.RLIMIT_CORE)!=(0,0):raise ValueError('Inherited core0 required')
    if any(p.exists() or p.is_symlink() for p in [JOB,JOURNAL]):raise ValueError('Fresh once-only output and journal required')
    os.umask(0o077);os.sched_setaffinity(0,{0});before=resources(prelaunch=True)
    command=[sys.executable,'-B',str(ROOT/'scripts/run_python.py'),'-B',str(ROOT/'scripts/run_upr_engineering_v2.py'),
        '--run',str(path),'--sha256',expected]
    JOB.mkdir(mode=0o700)
    record={'schema':'upr_engineering_launch_v2','protocol_sha256':expected,'approval_sha256':approvals,
        'command':command,'launcher_sha256':sha(__file__),'watchdog_sha256':SUPERVISOR_SHA,'core_limits':[0,0],
        'limits':LIMITS,'resources_before':before,'durable_phase_files':list(PHASE_FILES),
        'time_scopes':'Child watchdog270s and worker CPU180s; whole external wrapper300s plus5s kill grace.'}
    with (JOB/'launch_record.json').open('x') as stream:json.dump(record,stream,separators=(',',':'));stream.write('\n')
    peak=0;last=-1.;snapshot=before
    def probe():
        nonlocal peak,last,snapshot
        rss=0
        for pid in [os.getpid(),*[r['pid'] for r in owned_descendants()]]:
            try:rss+=int(Path('/proc',str(pid),'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (FileNotFoundError,ProcessLookupError):pass
        peak=max(peak,rss)
        if rss>LIMITS['RSS_bytes']:raise MemoryError('Owned aggregate RSS1GiB cap')
        now=time.monotonic()
        if now-last>=.5:
            integrity();snapshot=resources();last=now
    try:result=supervised(command,JOB/'worker.log',wall_seconds=LIMITS['child_wall_seconds'],grace_seconds=5,probe=probe,log_cap=LIMITS['log_bytes'])
    except Exception as error:result={'passed':False,'supervision_failure':type(error).__name__+': '+str(error)}
    try:
        integrity();authenticate(plan);snapshot=resources()
        summary=JOB/'summary.json'
        if not json.loads(summary.read_text())['passed']:raise ValueError('Worker criteria failed')
        result.update(all_pins_unchanged_after=True,summary_sha256=sha(summary))
    except Exception as error:result.update(passed=False,postcheck_failure=str(error))
    result.update(protocol_sha256=expected,approval_sha256=approvals,launch_sha256=sha(JOB/'launch_record.json'),
        launcher_sha256=sha(__file__),resources_after=snapshot,aggregate_RSS_peak_bytes=peak,core_limits=[0,0])
    body=(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n').encode()
    if len(body)>16384 or phase_bytes()+len(body)>LIMITS['complete_phase_bytes']:raise ValueError('Exit phase cap')
    with (JOB/'exit.json').open('xb') as stream:stream.write(body)
    print(json.dumps({'passed':result['passed'],'exit_sha256':sha(JOB/'exit.json')}))
    return int(not result['passed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare');parser.add_argument('--plan');parser.add_argument('--sha256')
    for n in ['root-review','root-sha256','peer-review','peer-sha256']:parser.add_argument('--'+n)
    args=parser.parse_args()
    if args.prepare:prepare(ROOT/args.prepare)
    elif all([args.plan,args.sha256,args.root_review,args.root_sha256,args.peer_review,args.peer_sha256]):
        raise SystemExit(launch(Path(args.plan),args.sha256,{args.root_review:args.root_sha256,args.peer_review:args.peer_sha256}))
    else:parser.error('Use --prepare or exact frozen plan/digest and both approvals')
