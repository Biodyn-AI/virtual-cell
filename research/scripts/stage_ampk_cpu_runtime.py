#!/usr/bin/env python3
"""Stage reviewed CPU wheels as inert data; no candidate package is imported."""
import argparse
import base64
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import resource
import shutil
import stat
import tempfile
import time
import zipfile

from stage_lm_payloads import (
    ReserveBudget, digest, download_payload, safe_path, unpack_wheel,
    write_inventory,
)

ROOT = Path('/home/ubuntu/virtual-human-cell')
MIB = 1024**2
GIB = 1024**3
DURABLE_STAGE_BYTES = 128*1024
BASE = 'results/ampk_cpu_runtime_metadata_v2.json'
OVERLAY = 'results/ampk_cpu_runtime_solver_overlay_v1.json'
EXPECTED = {'jax':'0.6.2','jaxlib':'0.6.2','equinox':'0.12.2','diffrax':'0.7.2',
    'optimistix':'0.1.0','lineax':'0.0.8','jaxtyping':'0.3.2','ml-dtypes':'0.5.3',
    'opt-einsum':'3.4.0','wadler-lindig':'0.1.7','numpy':'2.4.6','scipy':'1.17.1',
    'typing-extensions':'4.16.0'}


def read(path): return json.loads(Path(path).read_text())


def require_protocol(plan, actual, expected):
    if (plan.get('schema') != 'ampk_cpu_data_only_stage_v1'
            or actual != expected or plan.get('status') != 'FROZEN_ROOT_REVIEWED'
            or plan.get('action') != 'acquire_unpack_inventory_only'):
        raise ValueError('Exact AMPK schema, frozen data-only protocol and hash required')


def validate_wheel_layout(entries, occupied):
    """Fail before extraction on startup/install hooks or cross-wheel collisions."""
    names = set()
    for entry in entries:
        name = safe_path(entry.filename, allow_root=entry.is_dir())
        kind = stat.S_IFMT(entry.external_attr >> 16)
        if (entry.flag_bits & 1 or entry.compress_type not in (0,8)
                or kind not in (0,stat.S_IFREG,stat.S_IFDIR)
                or name.lower().endswith('.pth')
                or any(part.endswith('.data') for part in PurePosixPath(name).parts)):
            raise ValueError('Unsupported startup/install/special wheel member')
        if not entry.is_dir():
            if name in occupied or name in names:
                raise ValueError('Cross-wheel or duplicate file collision')
            names.add(name)
    return names


def verify_record(root):
    """Validate every extracted byte, allowing only RECORD's own empty digest."""
    root = Path(root)
    files = {str(path.relative_to(root)):path for path in root.rglob('*') if path.is_file()}
    records = [name for name in files if name.endswith('.dist-info/RECORD')]
    if len(records) != 1:
        raise ValueError('Exactly one wheel RECORD required')
    record = records[0]
    if files[record].stat().st_size > 8*MIB:
        raise ValueError('Wheel RECORD metadata cap')
    seen = set()
    for row in csv.reader(files[record].read_text().splitlines()):
        if len(row) != 3:
            raise ValueError('Malformed wheel RECORD row')
        relative, encoded, size = row
        name = safe_path(relative)
        if name != relative or name in seen or name not in files:
            raise ValueError('Duplicate/escaping/missing RECORD member')
        seen.add(name)
        if name == record:
            if encoded or size:
                raise ValueError('RECORD self row must have empty hash and size')
            continue
        checksum = base64.urlsafe_b64encode(bytes.fromhex(digest(files[name]))).rstrip(b'=').decode()
        if encoded != 'sha256='+checksum or size != str(files[name].stat().st_size):
            raise ValueError('Extracted bytes differ from complete wheel RECORD')
    if seen != set(files):
        raise ValueError('Extracted file absent from wheel RECORD')
    return {'hashed_files':len(files)-1,'record_sha256':digest(files[record])}


def inventory():
    base, overlay = read(ROOT/BASE), read(ROOT/OVERLAY)
    packages = base['packages'] | overlay['overrides']
    if {name:row['version'] for name,row in packages.items()} != EXPECTED:
        raise ValueError('Candidate version closure changed')
    artifacts = []
    for name,row in sorted(packages.items()):
        if row['mode'] == 'candidate_not_acquired':
            artifacts.append({'name':name,'version':row['version'],'kind':'wheel',
                'url':row['wheel_url'],'bytes':row['archive_bytes'],'SHA256':row['publisher_sha256'],
                'expanded_bytes':row['expanded_bytes'],'expected_entries':row['entry_count']})
    if (len(artifacts) != 10 or sum(x['bytes'] for x in artifacts) != 98275747
            or sum(x['expanded_bytes'] for x in artifacts) != 367456856):
        raise ValueError('Exact candidate archive/expanded totals changed')
    return artifacts, packages, overlay


def authenticate(plan):
    for relative, expected in plan['input_sha256'].items():
        path = ROOT/relative
        if not path.resolve().is_relative_to(ROOT) or digest(path) != expected:
            raise ValueError('Stage input changed: '+relative)
    artifacts, packages, overlay = inventory()
    if artifacts != plan['artifacts']:
        raise ValueError('Stage artifacts differ from publisher metadata')
    for source in plan['source_pins']:
        if digest(source['path']) != source['sha256']:
            raise ValueError('Private source changed')
    for name in ['numpy','scipy','typing-extensions']:
        package = packages[name]
        path = Path(package['dist_info'])
        if (digest(path/'METADATA') != package['metadata_sha256'] or
                digest(path/'RECORD') != package['record_sha256']):
            raise ValueError('Read-only reuse metadata changed')
        aggregate = hashlib.sha256()
        for relative, encoded, size in csv.reader((path/'RECORD').read_text().splitlines()):
            if not encoded: continue
            file = Path(package['site_root'])/relative
            actual = bytes.fromhex(digest(file))
            if encoded != 'sha256='+base64.urlsafe_b64encode(actual).rstrip(b'=').decode() or str(file.stat().st_size) != size:
                raise ValueError('Read-only reused bytes changed')
            aggregate.update(relative.encode()+b'\0'+actual)
        if aggregate.hexdigest() != overlay['read_only_reuse_verification'][name]['ordered_path_sha256_aggregate']:
            raise ValueError('Read-only reuse ordered inventory changed')


def prepare(path):
    artifacts, _, _ = inventory()
    source = read(ROOT/'results/ampk_rev1_source_acquisition_v1.json')['entries']
    source += read(ROOT/'results/ampk_source_comparison_acquisition_v1.json')['entries'][-1:]
    pins = [{'path':row['private_path'],'sha256':row['sha256']} for row in source]
    helper = read(ROOT/'results/ampk_source_readiness_acquisition_v1.json')['rows'][0]
    pins.append({'path':helper['private'],'sha256':helper['sha256']})
    inputs = [BASE,OVERLAY,'results/ampk_cpu_runtime_metadata_v1.json',
        'scripts/stage_ampk_cpu_runtime.py','tests/test_ampk_cpu_stage.py',
        'scripts/stage_lm_payloads.py','scripts/run_python.py','requirements.lock.txt',
        'results/ampk_rev1_source_acquisition_v1.json','results/ampk_source_comparison_acquisition_v1.json',
        'results/ampk_source_readiness_acquisition_v1.json','results/resource_budget_phase_v4.json']
    plan = {'schema':'ampk_cpu_data_only_stage_v1','status':'DRAFT_ROOT_REVIEW_REQUIRED',
        'action':'acquire_unpack_inventory_only','artifacts':artifacts,'source_pins':pins,
        'input_sha256':{name:digest(ROOT/name) for name in inputs},
        'private_cap_bytes':768*MIB,'working_reserve_bytes':128*MIB,
        'metadata_cap_bytes':8*MIB,'archive_and_expanded_bytes':465732603,
        'payload_body_bytes':98275747,'durable_stage_allowance_bytes':DURABLE_STAGE_BYTES,
        'wall_seconds':300,'kill_after_seconds':5,'CPU_count':1,'RSS_limit_bytes':512*MIB,
        'core_limits':[0,0],
        'minimum_MemAvailable_bytes':6*GIB,'minimum_filesystem_tmpfs_free_bytes':GIB,
        'project_cap_bytes':GIB,'other_durable_reserve_bytes':3*MIB,
        'run_directory':'runs/ampk_cpu_runtime_stage_v1',
        'runtime_import_install_or_source_call':False,'automatic_retries':0,
        'candidate_not_historical':True}
    authenticate(plan)
    with Path(path).open('x') as stream: json.dump(plan,stream,indent=2);stream.write('\n')
    print(json.dumps({'draft':str(path),'sha256':digest(path)}))


def run(protocol, expected, review, review_sha):
    plan = read(protocol)
    require_protocol(plan,digest(protocol),expected)
    if digest(review) != review_sha or resource.getrlimit(resource.RLIMIT_CORE) != (0,0):
        raise ValueError('Exact root review and inherited core limits[0,0] required')
    fixed = {'private_cap_bytes':768*MIB,'working_reserve_bytes':128*MIB,'metadata_cap_bytes':8*MIB,
        'archive_and_expanded_bytes':465732603,'payload_body_bytes':98275747,
        'durable_stage_allowance_bytes':DURABLE_STAGE_BYTES,'wall_seconds':300,'kill_after_seconds':5,
        'CPU_count':1,'RSS_limit_bytes':512*MIB,'minimum_MemAvailable_bytes':6*GIB,
        'core_limits':[0,0],
        'minimum_filesystem_tmpfs_free_bytes':GIB,'project_cap_bytes':GIB,
        'other_durable_reserve_bytes':3*MIB,'run_directory':'runs/ampk_cpu_runtime_stage_v1',
        'runtime_import_install_or_source_call':False,'automatic_retries':0,'candidate_not_historical':True}
    if any(plan.get(key) != value for key,value in fixed.items()):
        raise ValueError('Unsupported stage scope or limits')
    authenticate(plan)
    os.umask(0o077)
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_CPU,(300,300))
    run_dir = ROOT/plan['run_directory']
    if run_dir.exists(): raise ValueError('Fresh once-only run directory required')
    user_root = Path('/run/user')/str(os.getuid())
    rows = [line.split() for line in Path('/proc/self/mountinfo').read_text().splitlines()]
    if not any(row[4] == str(user_root) and row[row.index('-')+1] == 'tmpfs' for row in rows):
        raise ValueError('Private stage must be on user tmpfs')
    started=time.monotonic();last_scan=[-100.];private=[None]
    def live(reserve=0):
        now=time.monotonic()
        memory=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
        rss=int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
        if now-started>300 or rss>512*MIB or memory<6*GIB:
            raise RuntimeError('Stage wall/RSS/MemAvailable limit')
        if min(shutil.disk_usage(ROOT).free-DURABLE_STAGE_BYTES,shutil.disk_usage(user_root).free-reserve)<GIB:
            raise RuntimeError('Stage filesystem/tmpfs floor')
        if now-last_scan[0]>.5:
            if sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())+3*MIB+DURABLE_STAGE_BYTES>=GIB:
                raise RuntimeError('Stage project cap with future reserve')
            if private[0] is not None and sum(path.stat().st_blocks*512 for path in private[0].rglob('*'))>768*MIB:
                raise RuntimeError('Stage allocated tmpfs cap')
            last_scan[0]=now
    live(608338939)
    run_dir.mkdir(mode=0o700)
    private[0]=Path(tempfile.mkdtemp(prefix='vhcell-ampk-cpu-stage-',dir=user_root))
    private[0].chmod(0o700)
    archives=private[0]/'archives';archives.mkdir(mode=0o700)
    budget=ReserveBudget(640*MIB,{'wheel':465732603,'metadata':8*MIB},
        live_check=live,network_cap=98275747,reserve_check=live)
    failure=None;results=[];occupied=set()
    try:
        for artifact in plan['artifacts']:
            archive=archives/(artifact['name']+'.whl')
            acquisition=download_payload(artifact,archive,budget)
            with zipfile.ZipFile(archive) as wheel:
                occupied |= validate_wheel_layout(wheel.infolist(),occupied)
            destination=private[0]/artifact['name']
            records=unpack_wheel(archive,destination,artifact['expanded_bytes'],budget,artifact['expected_entries'])
            proof=verify_record(destination)
            manifest=write_inventory(private[0]/(artifact['name']+'.inventory.json'),records,budget)
            notices=[]
            for member in read(ROOT/OVERLAY)['license_metadata'][artifact['name']]['members']:
                file=destination/member['name']
                if file.stat().st_size != member['bytes']:
                    raise ValueError('Full license body differs from declared size')
                notices.append({'path':member['name'],'bytes':file.stat().st_size,'sha256':digest(file)})
            results.append({'name':artifact['name'],'private_path':str(destination),
                'archive':acquisition,'record':proof,'inventory':manifest,'notices':notices})
        authenticate(plan);live()
        if budget.network_bytes != 98275747:
            raise ValueError('Exact one-pass payload total changed')
    except Exception as error:
        failure={'type':type(error).__name__,'message':str(error)}
    summary={'passed':failure is None,'failure':failure,'protocol_sha256':expected,
        'core_limits':list(resource.getrlimit(resource.RLIMIT_CORE)),
        'root_review_sha256':review_sha,'private_prefix':str(private[0]),'artifacts':results,
        'elapsed_seconds':time.monotonic()-started,'received_bytes':budget.network_bytes,
        'reserved_private_bytes':budget.total,'RSS_peak_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'runtime_import_install_or_source_call':False}
    body=(json.dumps(summary,indent=2)+'\n').encode()
    if len(body)>24576: raise RuntimeError('Compact stage summary cap')
    (run_dir/'summary.json').write_bytes(body)
    print(json.dumps({'passed':failure is None,'summary_sha256':digest(run_dir/'summary.json'),'failure':failure}))
    return int(failure is not None)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare');parser.add_argument('--run');parser.add_argument('--sha256')
    parser.add_argument('--review');parser.add_argument('--review-sha256')
    arguments=parser.parse_args()
    if arguments.prepare: prepare(arguments.prepare)
    elif all([arguments.run,arguments.sha256,arguments.review,arguments.review_sha256]):
        raise SystemExit(run(arguments.run,arguments.sha256,arguments.review,arguments.review_sha256))
    else: parser.error('Use --prepare or all frozen run/review arguments')
