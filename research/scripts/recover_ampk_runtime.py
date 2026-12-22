#!/usr/bin/env python3
"""Restore the exact accepted wheels as inert files in a persistent private cache."""
import argparse
import json
import os
from pathlib import Path
import resource
import shutil
import stat
import sys
import time
import urllib.request
import zipfile

from stage_ampk_cpu_runtime import validate_wheel_layout, verify_record
from stage_lm_payloads import ReserveBudget, digest, download_payload, safe_path, unpack_wheel, write_inventory

ROOT = Path(__file__).resolve().parents[1]
MIB = 1024**2
GIB = 1024**3
CACHE_CAP = 512*MIB
CACHE = Path('/home/ubuntu/.cache/vhcell-ampk-recovery-v1')
RUNTIME = CACHE/'runtime'
OLD_PROTOCOL = 'models/ampk_cpu_runtime_stage_v1.json'
OLD_SUMMARY = 'runs/ampk_cpu_runtime_stage_v1/summary.json'
SCHEMA = 'ampk_inert_runtime_recovery_v1'
LIMITS = {'private_cache':str(CACHE), 'runtime_destination':str(RUNTIME),
    'total_cache_cap_bytes':CACHE_CAP, 'payload_body_bytes':98275747,
    'archive_and_expanded_bytes':465732603, 'metadata_cap_bytes':MIB,
    'phase_durable_cap_bytes':256*1024, 'minimum_MemAvailable_bytes':6*GIB,
    'minimum_root_free_bytes':GIB, 'future_project_reserve_bytes':3*MIB,
    'project_cap_bytes':GIB, 'CPU_affinity':[0], 'CPU_seconds':300,
    'child_wall_seconds':300, 'whole_wrapper_wall_seconds':330, 'kill_after_seconds':5,
    'RSS_limit_bytes':512*MIB, 'core_limits':[0,0],
    'run_directory':'runs/ampk_runtime_recovery_v1', 'automatic_retries':0,
    'candidate_import_install_or_model_call':False, 'old_paths_or_receipts_recreated':False}
INPUTS = {OLD_PROTOCOL, OLD_SUMMARY, 'results/ampk_cpu_runtime_metadata_v2.json',
    'results/ampk_cpu_runtime_solver_overlay_v1.json',
    'results/ampk_cpu_stage_saved_independent_review_v1.json',
    'results/ampk_source_recovery_v1.json',
    'models/ampk_source_recovery_plan_v1.json','results/ampk_source_recovery_completed_v1.json',
    'results/resource_budget_phase_v5.json','results/runtime_directory_loss_v1.json',
    'scripts/recover_ampk_runtime.py','tests/test_ampk_runtime_recovery.py',
    'scripts/stage_ampk_cpu_runtime.py','scripts/stage_lm_payloads.py',
    'scripts/supervise_lm_payloads.py','scripts/run_python.py','requirements.lock.txt',
    'scripts/launch_ampk_runtime_recovery.py','scripts/run_ampk_runtime_recovery.sh',
    'docs/AMPK_RUNTIME_RECOVERY.md','code_history/ampk_runtime_recovery_unexecuted_v1.zip',
    'models/ampk_runtime_recovery_draft_v1.json'}


def read(path): return json.loads(Path(path).read_text())


def require_plan(plan, actual, expected):
    if (actual != expected or plan.get('schema') != SCHEMA
            or plan.get('status') != 'FROZEN_ROOT_REVIEWED'
            or any(plan.get(key) != value for key,value in LIMITS.items())):
        raise ValueError('Exact frozen recovery schema/hash/limits required')


def authenticate_inputs(root, pins, expected_names):
    if set(pins) != set(expected_names):
        raise ValueError('Complete exact recovery input set required')
    for name, expected in pins.items():
        path = root/name
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()) or digest(path) != expected:
            raise ValueError('Recovery input changed: '+name)


def check_previous(artifacts, previous):
    rows = previous.get('artifacts',[])
    if (previous.get('passed') is not True or previous.get('received_bytes') != 98275747
            or len(rows) != len(artifacts) or len({row['name'] for row in rows}) != len(rows)):
        raise ValueError('Accepted original inert-stage evidence required')
    for artifact, row in zip(artifacts,rows):
        if (artifact['name'] != row['name'] or artifact['bytes'] != row['archive']['bytes']
                or artifact['SHA256'] != row['archive']['SHA256']):
            raise ValueError('Recovery differs from originally accepted archive')


def authenticate(plan):
    authenticate_inputs(ROOT, plan['input_sha256'], INPUTS)
    original = read(ROOT/OLD_PROTOCOL)
    if plan['artifacts'] != original['artifacts']:
        raise ValueError('Recovery artifact identities differ from pinned stage')
    check_previous(plan['artifacts'],read(ROOT/OLD_SUMMARY))
    if (len(plan['artifacts']) != 10 or sum(row['bytes'] for row in plan['artifacts']) != 98275747
            or sum(row['expanded_bytes'] for row in plan['artifacts']) != 367456856):
        raise ValueError('Exact ten-wheel closure required')
    source=read(ROOT/'results/ampk_source_recovery_v1.json')
    if source.get('passed') is not True or len(source['entries'])!=6:
        raise ValueError('Accepted six-file source recovery required')
    for row in source['entries']:
        path=Path(row['recovered_path'])
        if path.parent!=CACHE/'source' or path.is_symlink() or digest(path)!=row['sha256']:
            raise ValueError('Recovered source bytes changed')


def cache_usage(root):
    """Count the whole joint cache, including directories' allocated blocks."""
    if not root.exists() and not root.is_symlink(): return 0,0
    logical=0; allocated=0
    for path in [root]+list(root.rglob('*')):
        status=path.lstat()
        if (stat.S_ISLNK(status.st_mode) or status.st_uid != os.getuid()
                or not (stat.S_ISREG(status.st_mode) or stat.S_ISDIR(status.st_mode))
                or stat.S_IMODE(status.st_mode) != (0o700 if path.is_dir() else 0o600)):
            raise ValueError('Owned private regular0600/directory0700 cache without links required')
        allocated+=status.st_blocks*512
        if path.is_file(): logical+=status.st_size
    return logical,allocated


def check_resources(project, free, logical, allocated, memory):
    remaining=CACHE_CAP-allocated
    if (max(logical,allocated)>CACHE_CAP or memory<6*GIB
            or project+3*MIB+32768>=GIB
            or free-remaining-3*MIB<=GIB):
        raise RuntimeError('Joint-cache/root-free/project/MemAvailable recovery guard')


def resources():
    logical,allocated=cache_usage(CACHE)
    project=sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())
    free=shutil.disk_usage(ROOT).free
    memory=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
                if line.startswith('MemAvailable:'))
    check_resources(project,free,logical,allocated,memory)
    return {'project_path_visible_bytes':project,'root_free_bytes':free,
        'cache_logical_bytes':logical,'cache_allocated_bytes':allocated,
        'reserved_remaining_cache_bytes':CACHE_CAP-allocated,'MemAvailable_bytes':memory}


def require_fresh(paths):
    if any(path.exists() or path.is_symlink() for path in paths):
        raise ValueError('Fresh once-only recovery destinations/receipts required')


def post_resources():
    """Failure evidence must survive the very resource guard that stopped staging."""
    try: return resources(),None
    except Exception as error:
        failure={'type':type(error).__name__,'message':str(error)}
        return {'guard_error':failure},failure


def verify_notices(destination, notices):
    for row in notices:
        relative=safe_path(row['path']); path=destination/relative
        if path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
            raise ValueError('Full notice bytes differ from original accepted body')


def write_json(path, value, cap):
    body=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode()
    if len(body)>cap: raise ValueError('Compact recovery receipt cap')
    with path.open('xb') as stream: stream.write(body)
    path.chmod(0o600)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def http_error_302(self, request, response, status, message, headers):
        response.close()
        raise ValueError('Recovery redirects are not authorized')
    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def stage(plan, protocol_sha, approvals):
    os.umask(0o077)
    if resource.getrlimit(resource.RLIMIT_CORE)!=(0,0) or os.getuid()!=1000:
        raise ValueError('uid1000/core0 required')
    if 0 not in os.sched_getaffinity(0): raise ValueError('CPU0 unavailable')
    os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_CPU,(300,300))
    authenticate(plan)
    run=ROOT/plan['run_directory']
    require_fresh([RUNTIME,run])
    # The separately reviewed source recovery creates the joint parent first.
    if not CACHE.is_dir() or CACHE.parent.is_symlink(): raise ValueError('Owned existing persistent parent required')
    before=resources(); run.mkdir(mode=0o700); RUNTIME.mkdir(mode=0o700)
    archives=RUNTIME/'archives';archives.mkdir(mode=0o700)
    started=time.monotonic();last=[-1.0];failure=None;rows=[];occupied=set()
    def live(reserve=0):
        now=time.monotonic()
        rss=int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
        if now-started>300 or rss>512*MIB: raise RuntimeError('Stage wall/RSS limit')
        if now-last[0]>.5:
            resources();last[0]=now
    budget=ReserveBudget(CACHE_CAP,{'wheel':465732603,'metadata':MIB},
                         live_check=live,network_cap=98275747,reserve_check=live)
    original={row['name']:row for row in read(ROOT/OLD_SUMMARY)['artifacts']}
    opener=urllib.request.build_opener(NoRedirect()).open
    try:
        for artifact in plan['artifacts']:
            archive=archives/(artifact['name']+'.whl')
            acquired=download_payload(artifact,archive,budget,opener=opener)
            with zipfile.ZipFile(archive) as wheel:
                occupied|=validate_wheel_layout(wheel.infolist(),occupied)
            destination=RUNTIME/artifact['name']
            entries=unpack_wheel(archive,destination,artifact['expanded_bytes'],budget,artifact['expected_entries'])
            record=verify_record(destination)
            if record!=original[artifact['name']]['record']:
                raise ValueError('RECORD proof differs from accepted original')
            inventory=write_inventory(RUNTIME/(artifact['name']+'.inventory.json'),entries,budget)
            if inventory!=original[artifact['name']]['inventory']:
                raise ValueError('Per-file content inventory differs from accepted original')
            notices=original[artifact['name']]['notices'];verify_notices(destination,notices)
            rows.append({'name':artifact['name'],'version':artifact['version'],
                'original_private_path':original[artifact['name']]['private_path'],
                'recovered_path':str(destination),'archive_path':str(archive),
                'archive':acquired,'record':record,'inventory':inventory,'notices':notices})
        authenticate(plan);resources()
        if budget.network_bytes!=98275747:raise ValueError('Exact one-pass body count changed')
    except Exception as error:
        failure={'type':type(error).__name__,'message':str(error)}
    after,post_failure=post_resources()
    failure=failure or post_failure
    summary={'schema':SCHEMA,'passed':failure is None,'failure':failure,
        'protocol_sha256':protocol_sha,'approval_sha256':approvals,
        'cache_root':str(CACHE),'runtime_prefix':str(RUNTIME),'artifacts':rows,
        'resources_before':before,'resources_after':after,
        'received_bytes':budget.network_bytes,'reserved_runtime_bytes':budget.total,
        'elapsed_seconds':time.monotonic()-started,'core_limits':[0,0],
        'runtime_import_install_activation_or_source_model_call':False,
        'old_private_paths_recreated':False,'automatic_retries':0}
    write_json(run/'summary.json',summary,24576)
    print(json.dumps({'passed':failure is None,'failure':failure,'summary_sha256':digest(run/'summary.json')}))
    return int(failure is not None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True);parser.add_argument('--sha256',required=True)
    parser.add_argument('--root-review',required=True);parser.add_argument('--root-review-sha256',required=True)
    parser.add_argument('--peer-review',required=True);parser.add_argument('--peer-review-sha256',required=True)
    args=parser.parse_args(); plan=read(args.run)
    require_plan(plan,digest(args.run),args.sha256)
    approvals={args.root_review:args.root_review_sha256,args.peer_review:args.peer_review_sha256}
    for name,expected in approvals.items():
        if digest(ROOT/name)!=expected:raise ValueError('Recovery approval changed')
    return stage(plan,args.sha256,approvals)


if __name__=='__main__':raise SystemExit(main())
