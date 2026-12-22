"""Acquire one exact SBML blob; frozen authorization precedes HTTP/static parsing."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'vhcell.pancreas_source_acquisition_plan.v1'
PARENT = Path('/home/ubuntu/.cache/vhcell-mtor-source-v1')
DEST = PARENT/'pancreas_model_0_9_6_v1'
RESULT = ROOT/'results/pancreas_source_acquisition_v1.json'
PHASE = 'results/resource_budget_phase_v7.json'
PHASE_SHA = 'f2d683eb91173af2595426268eab02f8e72ed84d8c1ef502fe75bfee18e1c2aa'
SELECTED = {'repository': 'matthiaskoenig/pancreas-model', 'tag': '0.9.6',
    'commit': '7fe729f559140745632c4f912d499f8dc3b2e305', 'source_path': 'models/pancreas_deepa.xml',
    'filename': 'pancreas_deepa.xml', 'bytes': 242731,
    'git_blob_sha1': '8a0f0f555f8e330168be9e763adc71c87a8ff66f',
    'url': 'https://raw.githubusercontent.com/matthiaskoenig/pancreas-model/7fe729f559140745632c4f912d499f8dc3b2e305/models/pancreas_deepa.xml'}
SUPPORT = {'scripts/acquire_masspy_rbc_sources.py': '5bf136de607d83fd25245a9608b6444b87211673f8d528b2e05d1d2402428d90',
           'scripts/acquire_mtor_source_v1.py': '776aaa54b782eb78926ec2e1866ec32a8e2b5ae78e2e3bbe568b3767b10ce8b5'}
PHASE_FILES = ['scripts/acquire_pancreas_source_v1.py', 'tests/test_pancreas_source_acquisition.py',
    'docs/PANCREAS_SOURCE_ACQUISITION.md', 'models/pancreas_source_acquisition_draft_v1.json',
    'models/pancreas_source_acquisition_protocol_v1.json', 'results/pancreas_source_acquisition_v1.json',
    'results/pancreas_source_acquisition_completed_v1.json',
    'results/pancreas_source_acquisition_independent_review_v1.json',
    'results/pancreas_source_acquisition_root_review_v1.json',
    'code_history/review_pancreas_source_v1_metabolism.py', 'code_history/review_pancreas_source_v1_root.py']
CODE_CAP = 49152  # Other corrected-Riz access phase separately reserved16KiB.


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def support():
    modules = []
    for index, (name, expected) in enumerate(SUPPORT.items()):
        if sha(ROOT/name) != expected: raise ValueError('Reviewed acquisition helper changed')
        spec = importlib.util.spec_from_file_location('pinned_source_helper_'+str(index), ROOT/name)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); modules.append(module)
    return modules


def require_frozen(plan):
    if (plan.get('schema') != SCHEMA or plan.get('status') != 'FROZEN_ROOT_AUTHORIZED'
            or plan.get('source') != SELECTED or plan.get('destination') != str(DEST)
            or plan.get('phase_files') != PHASE_FILES):
        raise ValueError('Exact frozen root-authorized source-only plan required')


def require_fresh(destination, output):
    if any(p.exists() or p.is_symlink() for p in (destination, output)):
        raise ValueError('Fresh source child and result required; no retry')


def write_exclusive(path, body):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'wb') as stream: stream.write(body)


def inspect_verified(body, row, parser=ET.fromstring):
    blob = hashlib.sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest()
    if len(body) != row['bytes'] or blob != row['git_blob_sha1']:
        raise ValueError('Selected source length/Git blob mismatch')
    digest = hashlib.sha256(body).hexdigest()  # Before any XML parse.
    xml = parser(body)
    local = lambda element: element.tag.rsplit('}', 1)[-1]
    models = [element for element in xml if local(element) == 'model']
    if local(xml) != 'sbml' or len(models) != 1: raise ValueError('One native SBML model required')
    notes = [element for element in xml.iter() if local(element) == 'notes']
    links = sorted({value for note in notes for element in note.iter() for value in element.attrib.values()
                    if value.startswith(('http://', 'https://')) and any(t in value.lower() for t in ('license', 'creativecommons', 'gnu.org'))})
    return digest, {'sbml_attributes': xml.attrib, 'model_attributes': models[0].attrib,
                    'license_related_note_links': links, 'static_readiness_audit_pending': True}


def phase_bytes():
    total = 0
    for name in PHASE_FILES:
        p = ROOT/name
        if p.is_symlink(): raise ValueError('Code-phase alias rejected')
        if p.exists(): total += p.stat().st_size
    return total


def check_resources(visible, free, memory, code, cache_bytes, cache_allocated, new_bytes, new_allocated):
    if (not 0 <= code <= CODE_CAP or max(new_bytes, new_allocated) > 262144
            or max(cache_bytes, cache_allocated) + max(0, 262144-new_allocated) > 2*1024**2):
        raise ValueError('Own code/new source/parent cache cap failed')
    remaining_code = CODE_CAP-code + 16384
    remaining_cache = max(0, 2*1024**2-cache_allocated)
    if (visible + 2*1024**2 + remaining_code >= 1024**3
            or free - 2*1024**2 - remaining_code - remaining_cache <= 1024**3
            or memory < 6*1024**3): raise ValueError('Project/free/memory future reserve failed')


def resources(guards):
    if sha(ROOT/PHASE) != PHASE_SHA: raise ValueError('v7 budget changed')
    if (PARENT.is_symlink() or not PARENT.is_dir() or PARENT.stat().st_uid != os.getuid()
            or PARENT.stat().st_mode & 0o777 != 0o700): raise ValueError('Original owned cache required')
    if any(p.is_symlink() for p in PARENT.parents): raise ValueError('Cache ancestor alias rejected')
    visible = sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    free = shutil.disk_usage(ROOT).free
    memory = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    cache_bytes, allocated = guards.cache_usage(PARENT); new_bytes, new_allocated = guards.cache_usage(DEST)
    code = phase_bytes(); check_resources(visible, free, memory, code, cache_bytes, allocated, new_bytes, new_allocated)
    return {'project_bytes': visible, 'root_free_bytes': free, 'MemAvailable_bytes': memory,
            'own_code_bytes': code, 'other_access_code_reserved': 16384,
            'parent_source_bytes': cache_bytes, 'parent_source_allocated': allocated,
            'new_source_bytes': new_bytes, 'new_source_allocated': new_allocated}


class CapturedResponse:
    """Retain the bounded streamed prefix even if the pinned helper rejects it."""
    def __init__(self, response, captured):
        self.response, self.captured = response, captured
        self.status, self.headers = response.status, response.headers
    def read(self, size):
        if size < 0 or len(self.captured)+size > SELECTED['bytes']+1:
            raise ValueError('Unexpected unbounded helper read')
        body = self.response.read(size); self.captured.extend(body); return body
    def __enter__(self): return self
    def __exit__(self, *args): self.response.close()


def authenticate(plan_path, expected, plan):
    if sha(plan_path) != expected: raise ValueError('Acquisition plan changed')
    for name, digest in plan['input_sha256'].items():
        p = ROOT/name
        if Path(name).is_absolute() or '..' in Path(name).parts or p.is_symlink() or sha(p) != digest:
            raise ValueError('Pinned input changed: '+name)


def acquire(plan_path, expected):
    plan = json.loads(plan_path.read_text()); require_frozen(plan); authenticate(plan_path, expected, plan)
    transport, guards = support(); require_fresh(DEST, RESULT); before = resources(guards)
    if os.getuid() != 1000 or 0 not in os.sched_getaffinity(0): raise ValueError('uid1000/CPU0 required')
    os.sched_setaffinity(0, {0}); os.mkdir(DEST, 0o700)
    captured = bytearray(); result = {'schema': 'vhcell.pancreas_source_acquisition.v1', 'passed': False,
        'plan_sha256': expected, 'source': SELECTED, 'private_path': str(DEST), 'resources_before': before,
        'own_HTTP_body_read_bound': 242732, 'other_Riz_HTTP_bound': 16385, 'joint_HTTP_body_bound': 259117,
        'joint_HTTP_cap': 262144, 'own_code_cap': CODE_CAP, 'other_code_reserved': 16384,
        'joint_code_cap': 65536, 'model_rate_solver_calls': 0, 'automatic_retry': False}
    opener = urllib.request.build_opener(guards.NoRedirect()).open
    def capture_open(request, timeout):
        try: response = opener(request, timeout=timeout)
        except urllib.error.HTTPError as error: error.close(); raise
        return CapturedResponse(response, captured)
    try:
        body = transport.fetch_blob(SELECTED['url'], SELECTED['bytes'], SELECTED['git_blob_sha1'], opener=capture_open)
        # The complete exact blob is retained before subsequent structural inspection.
        write_exclusive(DEST/SELECTED['filename'], body)
        digest, structure = inspect_verified(body, SELECTED)
        result.update(passed=True, source_sha256=digest, structure=structure)
    except Exception as error:
        result['error'] = type(error).__name__+': '+str(error)
        if captured and not (DEST/SELECTED['filename']).exists(): write_exclusive(DEST/'failed_response.bin', captured)
    try: authenticate(plan_path, expected, plan); result['resources_after'] = resources(guards)
    except Exception as error: result.update(passed=False, post_integrity_error=str(error))
    result['HTTP_body_bytes_read'] = len(captured)
    result['private_files'] = {p.name: {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in DEST.iterdir() if p.is_file()}
    encoded = (json.dumps(result, separators=(',', ':'), allow_nan=False)+'\n').encode()
    if len(encoded)>8192 or phase_bytes()+len(encoded)>CODE_CAP: raise ValueError('Result code-phase cap')
    write_exclusive(RESULT, encoded)
    print(json.dumps({'passed': result['passed'], 'result': str(RESULT), 'sha256': sha(RESULT)}))
    if not result['passed']: raise SystemExit(1)


def prepare(path):
    _, guards = support(); before = resources(guards); require_fresh(DEST, RESULT)
    names = list(SUPPORT)+['scripts/acquire_pancreas_source_v1.py', 'tests/test_pancreas_source_acquisition.py',
        'docs/PANCREAS_SOURCE_ACQUISITION.md', 'results/human_beta_cell_candidates_v1.json', PHASE]
    plan = {'schema': SCHEMA, 'status': 'DRAFT', 'source': SELECTED, 'destination': str(DEST),
        'phase_files': PHASE_FILES, 'input_sha256': {n: sha(ROOT/n) for n in names},
        'resource_v7_sha256': PHASE_SHA, 'resources_at_preparation': before,
        'authorization': 'Root explicitly authorized once source-only fetch after synthetic controls/resource guards pass; no additional checkpoint. No model/rate/solver authorization.',
        'joint_source_bound': 259117, 'joint_code_cap': 65536, 'own_code_cap': CODE_CAP,
        'root_or_author_outer_command': 'CPU0/core0/PYTHONDONTWRITEBYTECODE=1; timeout90s TERM/kill5s; exactly one acquire invocation.'}
    write_exclusive(path, (json.dumps(plan, separators=(',', ':'))+'\n').encode())
    print(json.dumps({'draft': str(path), 'sha256': sha(path), 'HTTP_calls': 0}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--prepare', type=Path)
    parser.add_argument('--plan', type=Path); parser.add_argument('--plan-sha256'); args = parser.parse_args()
    if args.prepare: prepare(args.prepare)
    elif args.plan and args.plan_sha256: acquire(args.plan, args.plan_sha256)
    else: parser.error('Explicit prepare or frozen plan/hash required')
