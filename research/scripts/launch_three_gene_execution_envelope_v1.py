"""A narrower computational envelope for the unchanged frozen V5 worker."""
import argparse
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_three_gene_expression_v5 import ROOT,require_plan,authenticate as authenticate_source,digest,FULL_JOURNAL,JOURNAL_CAP,journal_inventory
from launch_three_gene_expression_v5 import CODE_FILES as SOURCE_FILES
from supervise_lm_payloads import supervised,owned_descendants

SOURCE_PROTOCOL='models/three_gene_expression_v5.json'
SOURCE_SHA='0e639dadff095566990e9439e90cb2baf5b3ec023556e74ad3138d3ddd51be44'
SOURCE_APPROVALS={'results/three_gene_expression_root_review_v5.json':'2f7b7c1b9d6aaa7ad49fdf65425ffacb75c048630e29e15fde48ab52fb36a7d5',
 'results/three_gene_expression_prelaunch_review_v5.json':'f79eb46bc540fbecf88963a080b24ad0187ff527cb711877586b527257138436'}
APPROVAL_PATHS=('results/three_gene_execution_envelope_root_review_v1.json','results/three_gene_execution_envelope_prelaunch_review_v1.json')
RESOURCE='results/resource_budget_phase_v20.json'
RESOURCE_SHA='b064f8413389515ebd9c3dc68a74e1593d571cc17986230cb0ca443aac0a5a52'
LIMITS={'RSS_bytes':2147483648,'prelaunch_MemAvailable_bytes':8589934592,'live_MemAvailable_bytes':6442450944,
 'CPU_seconds':900,'child_wall_seconds':1080,'whole_wall_seconds':1110,'rolling_reserve_bytes':1179648,'maximum_code_bytes':32768}
INPUTS=('scripts/launch_three_gene_execution_envelope_v1.py','tests/test_three_gene_execution_envelope_v1.py',RESOURCE)
ENVELOPE_FILES=(*INPUTS[:2],'models/three_gene_execution_envelope_v1_draft.json','models/three_gene_execution_envelope_v1.json',
 'code_history/review_three_gene_execution_envelope_root_v1.py','results/three_gene_execution_envelope_root_review_v1.json',
 'code_history/review_three_gene_execution_envelope_prelaunch_v1.py','results/three_gene_execution_envelope_prelaunch_review_v1.json',
 'results/three_gene_execution_envelope_preservation_v1.json')


def require_envelope(envelope,source):
    require_plan(source)
    if (envelope.get('schema')!='three_gene_execution_envelope_v1' or envelope.get('status')!='FROZEN'
            or envelope.get('source_protocol')!=SOURCE_PROTOCOL or envelope.get('source_sha256')!=SOURCE_SHA
            or envelope.get('source_approvals')!=SOURCE_APPROVALS or envelope.get('limits')!=LIMITS
            or set(envelope.get('input_sha256',{}))!=set(INPUTS)
            or LIMITS['RSS_bytes']>source['limits']['RSS_bytes']
            or LIMITS['live_MemAvailable_bytes']!=source['limits']['MemAvailable_min_bytes']
            or LIMITS['prelaunch_MemAvailable_bytes']<LIMITS['live_MemAvailable_bytes']+LIMITS['RSS_bytes']
            or any(LIMITS[k]!=source['limits'][k] for k in ['CPU_seconds','child_wall_seconds','whole_wall_seconds','rolling_reserve_bytes'])):
        raise ValueError('Exact frozen source and narrower computational envelope required')


def authenticate(envelope):
    if digest(ROOT/SOURCE_PROTOCOL)!=SOURCE_SHA:raise ValueError('Frozen source protocol changed')
    source=json.loads((ROOT/SOURCE_PROTOCOL).read_text());require_plan(source);authenticate_source(source)
    for name,sha in SOURCE_APPROVALS.items():
        if digest(ROOT/name)!=sha:raise ValueError('Source approval changed')
    for name,sha in envelope['input_sha256'].items():
        if digest(ROOT/name)!=sha:raise ValueError('Envelope input changed: '+name)
    if envelope['input_sha256'][RESOURCE]!=RESOURCE_SHA:raise ValueError('Resource receipt changed')
    return source


def require_fresh(paths):
    if any(p.exists() or p.is_symlink() for p in paths):raise ValueError('Fresh once-only source output paths required')


def require_approvals(approvals,reports):
    if (set(approvals)!=set(APPROVAL_PATHS) or set(reports)!=set(APPROVAL_PATHS)
            or any(reports[n].get('passed') is not True for n in APPROVAL_PATHS)):
        raise ValueError('Exact distinct passed root and peer approvals required')


def check_memory(memory,rss,prelaunch=False):
    floor=LIMITS['prelaunch_MemAvailable_bytes'] if prelaunch else LIMITS['live_MemAvailable_bytes']
    if rss>LIMITS['RSS_bytes'] or memory<floor:raise RuntimeError('Envelope RSS2GiB/pre8GiB/live6GiB guard')


def launch_record(expected,approvals,command,snapshot,source):
    return {'protocol_sha256':SOURCE_SHA,'source_protocol_sha256':SOURCE_SHA,'envelope_sha256':expected,
        'approval_sha256':approvals,'source_approval_sha256':SOURCE_APPROVALS,'command':command,
        'launcher_sha256':digest(__file__),'source_launcher_sha256':source['input_sha256']['scripts/launch_three_gene_expression_v5.py'],
        'watchdog_sha256':digest(ROOT/'scripts/supervise_lm_payloads.py'),'limits':LIMITS,'core_limits':[0,0],
        'resources_before':snapshot,'durable_phase_files':SOURCE_FILES,'envelope_durable_files':ENVELOPE_FILES}


def prepare(path):
    target=ROOT/path
    if target.exists():raise ValueError('Preserve existing envelope')
    envelope={'schema':'three_gene_execution_envelope_v1','status':'DRAFT','source_protocol':SOURCE_PROTOCOL,
        'source_sha256':SOURCE_SHA,'source_approvals':SOURCE_APPROVALS,'limits':LIMITS,
        'input_sha256':{n:digest(ROOT/n) for n in INPUTS},
        'scope':'Computational limits only. Worker, scientific profile, criteria, outputs and journal are unchanged; observed V4 RSS is supporting evidence, not a guarantee.'}
    source=authenticate(envelope);require_envelope(dict(envelope,status='FROZEN'),source)
    with target.open('x') as stream:json.dump(envelope,stream,separators=(',',':'));stream.write('\n')
    print(json.dumps({'draft_sha256':digest(target),'bytes':target.stat().st_size}))


def launch(path,expected,approvals):
    envelope=json.loads(Path(path).read_text());source=authenticate(envelope);require_envelope(envelope,source)
    def integrity():
        if digest(path)!=expected or digest(ROOT/SOURCE_PROTOCOL)!=SOURCE_SHA:raise ValueError('Envelope/source protocol changed')
        for name,sha in [*SOURCE_APPROVALS.items(),*approvals.items()]:
            if digest(ROOT/name)!=sha:raise ValueError('Envelope approval changed')
        require_approvals(approvals,{n:json.loads((ROOT/n).read_text()) for n in approvals})
    integrity()
    if resource.getrlimit(resource.RLIMIT_CORE)!=(0,0):raise ValueError('Inherited core0 required')
    os.umask(0o077);os.sched_setaffinity(0,{0})
    output=ROOT/source['run_directory'];record=ROOT/'runs/three_gene_expression_v5_launch.json'
    log=ROOT/'runs/three_gene_expression_v5.log';exit_path=ROOT/'runs/three_gene_expression_v5_exit.json'
    require_fresh([output,record,log,exit_path,FULL_JOURNAL])
    peak=0;last=-1.;snapshot={}
    def probe():
        nonlocal peak,last,snapshot
        rss=0
        for pid in [os.getpid(),*[p['pid'] for p in owned_descendants()]]:
            try:rss+=int((Path('/proc')/str(pid)/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (FileNotFoundError,ProcessLookupError):pass
        peak=max(peak,rss)
        if rss>LIMITS['RSS_bytes']:raise RuntimeError('Envelope owned RSS2GiB cap')
        now=time.monotonic()
        if now-last<.5:return
        memory=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
        check_memory(memory,rss)
        code=sum((ROOT/n).stat().st_size for n in SOURCE_FILES if (ROOT/n).is_file())
        own=sum((ROOT/n).stat().st_size for n in ENVELOPE_FILES if (ROOT/n).is_file())
        raw=(output/'raw.npz').stat().st_size if (output/'raw.npz').is_file() else 0
        remaining=163840-code+32768-raw+32768-own
        journal=journal_inventory(FULL_JOURNAL)
        private=max(sum(v['bytes'] for v in journal.values()),sum(v['allocated_bytes'] for v in journal.values())+(FULL_JOURNAL.stat().st_blocks*512 if FULL_JOURNAL.exists() else 0))
        project=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file());free=shutil.disk_usage(ROOT).free
        if (code>163840 or own>32768 or raw>32768 or project+1179648+remaining>=1073741824
                or free-1179648-remaining-(JOURNAL_CAP-private)<=1073741824):raise RuntimeError('Source/envelope/journal/project/free guard')
        integrity()
        snapshot=dict(code_bytes=code,envelope_code_bytes=own,raw_bytes=raw,project_bytes=project,root_free_bytes=free,
            MemAvailable_bytes=memory,owned_RSS_bytes=rss,remaining_phase_bytes=remaining,full_state_journal_bytes=private)
        last=now
    command=[sys.executable,'-B',str(ROOT/'scripts/run_python.py'),'-B',str(ROOT/'scripts/run_three_gene_expression_v5.py'),
        '--run',str(ROOT/SOURCE_PROTOCOL),'--sha256',SOURCE_SHA]
    probe();check_memory(snapshot['MemAvailable_bytes'],snapshot['owned_RSS_bytes'],prelaunch=True)
    with record.open('x') as stream:json.dump(launch_record(expected,approvals,command,snapshot,source),stream,separators=(',',':'));stream.write('\n')
    try:result=supervised(command,log,wall_seconds=1080,grace_seconds=5,probe=probe,log_cap=4096)
    except Exception as error:result={'passed':False,'supervision_error':type(error).__name__+': '+str(error)}
    try:
        authenticate(envelope);integrity();last=-1.;probe()
        summary=output/'summary.json'
        if json.loads(summary.read_text())['passed'] is not True:raise ValueError('Worker assessment failed')
        result.update(all_pins_unchanged_after=True,summary_sha256=digest(summary),raw_sha256=digest(output/'raw.npz'))
    except Exception as error:result.update(passed=False,integrity_or_assessment_error=str(error))
    result.update(protocol_sha256=SOURCE_SHA,source_protocol_sha256=SOURCE_SHA,envelope_sha256=expected,
        approval_sha256=approvals,source_approval_sha256=SOURCE_APPROVALS,launcher_sha256=digest(__file__),
        launch_sha256=digest(record),limits=LIMITS,resources_after=snapshot,aggregate_RSS_peak_bytes=peak,core_limits=[0,0])
    body=(json.dumps(result,separators=(',',':'))+'\n').encode()
    if len(body)>8192 or sum((ROOT/n).stat().st_size for n in SOURCE_FILES if (ROOT/n).is_file())+len(body)>163840:
        raise ValueError('Source exit/evidence cap')
    with exit_path.open('xb') as stream:stream.write(body)
    print(json.dumps({'passed':result['passed'],'exit_sha256':digest(exit_path)}))
    return int(not result['passed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare');parser.add_argument('--envelope');parser.add_argument('--sha256')
    for name in ['root-review','root-sha256','peer-review','peer-sha256']:parser.add_argument('--'+name)
    args=parser.parse_args()
    if args.prepare:prepare(args.prepare)
    elif all([args.envelope,args.sha256,args.root_review,args.root_sha256,args.peer_review,args.peer_sha256]):
        raise SystemExit(launch(args.envelope,args.sha256,{args.root_review:args.root_sha256,args.peer_review:args.peer_sha256}))
    else:parser.error('Use --prepare or exact reviewed --envelope/--sha256 and approvals')
