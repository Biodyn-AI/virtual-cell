"""Acquire two pinned CC0 files; parse XML structure only, never evaluate it."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'vhcell.mtor_source_acquisition_plan.v1'
CACHE = Path('/home/ubuntu/.cache/vhcell-mtor-source-v1')
MIB = 1024**2
SOURCES = [
    {'filename': 'BIOMD0000000580_url.xml', 'bytes': 124737,
     'sha256': 'ea8644c74f15bc5f0898d65c0d1bef000b38b2e38f28f8e732aeeadc8eeaf79a',
     'url': 'https://www.biomodels.org/model/download/BIOMD0000000580?filename=BIOMD0000000580_url.xml'},
    {'filename': 'curation_notes.txt', 'bytes': 272,
     'sha256': '843cd5eaa53a56534bf14455e1802026b62a791c26ba522dc83561a0f986a45a',
     'url': 'https://www.biomodels.org/model/download/BIOMD0000000580?filename=curation_notes.txt'},
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require_plan(plan):
    if (plan.get('schema') != SCHEMA or plan.get('status') != 'FROZEN_ROOT_REVIEWED'
            or plan.get('sources') != SOURCES or plan.get('cache') != str(CACHE)):
        raise ValueError('Exact frozen source-only plan required')


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Reject and close redirects without draining their response bodies."""
    def http_error_302(self, request, response, status, message, headers):
        response.close()
        raise ValueError('Redirect not in the source acquisition contract')
    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def verify_body(body, row):
    if len(body) != row['bytes'] or hashlib.sha256(body).hexdigest() != row['sha256']:
        raise ValueError('Source length or publisher digest mismatch')


def fetch(row, opener):
    request = urllib.request.Request(row['url'], headers={'Accept-Encoding': 'identity'})
    try:
        response = opener(request, timeout=20)
    except urllib.error.HTTPError as error:
        error.close()  # Never drain a server error body outside the read bound.
        raise
    with response:
        if (response.status != 200 or response.headers.get('Content-Encoding', 'identity') != 'identity'
                or (response.headers.get('Content-Length') is not None
                    and int(response.headers['Content-Length']) != row['bytes'])):
            raise ValueError('Full unencoded source response required')
        body = response.read(row['bytes'] + 1)
        verify_body(body, row)
        return body, {'status': response.status,
                      'Content-Type': response.headers.get('Content-Type'),
                      'Content-Length': response.headers.get('Content-Length')}


def write_exclusive(path, body):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        stream.write(body)


def cache_usage(path):
    if path.is_symlink():
        raise ValueError('Private cache symlink rejected')
    paths = list(path.rglob('*')) if path.exists() else []
    if any(item.is_symlink() for item in paths):
        raise ValueError('Private cache symlink rejected')
    logical = sum(item.stat().st_size for item in paths if item.is_file())
    allocated = sum(item.stat().st_blocks * 512 for item in paths)
    if path.exists(): allocated += path.stat().st_blocks * 512
    return logical, allocated


def check_resources(project, free, logical, allocated):
    # Reserve the full separate private cap, not just the two small payloads.
    if (project + 3*MIB + 65536 >= 1024**3 or max(logical, allocated) > 2*MIB
            or free - max(0, 2*MIB - allocated) - 3*MIB <= 1024**3):
        raise ValueError('Project/private/rootfs reserve guard failed')


def require_fresh(output, cache):
    if output.exists() or output.is_symlink() or cache.exists() or cache.is_symlink():
        raise ValueError('Fresh source prefix and receipt required; no retries')


def resources():
    project = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())
    free = shutil.disk_usage(ROOT).free
    logical, allocated = cache_usage(CACHE)
    check_resources(project, free, logical, allocated)
    return {'project_path_visible_bytes': project, 'rootfs_free_bytes': free,
            'private_regular_bytes': logical, 'private_allocated_bytes': allocated}


def static_summary(body):
    """Count declarations and retain explicit top-level unit fields only."""
    if b'<!DOCTYPE' in body.upper() or b'<!ENTITY' in body.upper():
        raise ValueError('External/entity declarations rejected')
    tree = ET.fromstring(body)
    local = lambda element: element.tag.rsplit('}', 1)[-1]
    models = [element for element in tree if local(element) == 'model']
    if local(tree) != 'sbml' or len(models) != 1:
        raise ValueError('One native SBML model required')
    model = models[0]
    return {'sbml_attributes': tree.attrib, 'model_attributes': model.attrib,
            **{label: sum(local(element) == tag for element in model.iter())
               for label, tag in [('species', 'species'), ('reactions', 'reaction'),
                                  ('kinetic_laws', 'kineticLaw'), ('unit_definitions', 'unitDefinition')]},
            'source_imports': 0, 'math_evaluations': 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    args = parser.parse_args()
    plan_path = Path(args.plan)
    if sha(plan_path) != args.plan_sha256:
        raise ValueError('Plan digest mismatch')
    plan = json.loads(plan_path.read_text())
    require_plan(plan)  # No directories/network/source parse before authorization.
    def authenticate():
        if sha(plan_path) != args.plan_sha256:
            raise ValueError('Plan changed during acquisition')
        for name, expected in plan['input_sha256'].items():
            path = ROOT / name
            if Path(name).is_absolute() or '..' in Path(name).parts or sha(path) != expected:
                raise ValueError('Pinned input changed: ' + name)
    authenticate()
    output = ROOT / 'results/mtor_source_acquisition_v1.json'
    require_fresh(output, CACHE)
    for ancestor in (CACHE.parent, *CACHE.parent.parents):
        if ancestor.is_symlink() or not ancestor.is_dir():
            raise ValueError('Existing real cache ancestors required')
    if os.getuid() != 1000 or CACHE.parent.stat().st_uid != os.getuid():
        raise ValueError('Owned uid1000 cache parent required')
    if 0 not in os.sched_getaffinity(0): raise ValueError('CPU0 unavailable')
    os.sched_setaffinity(0, {0})
    before = resources()
    os.mkdir(CACHE, 0o700)
    entries = []
    receipt = {'schema': 'vhcell.mtor_source_acquisition.v1', 'passed': False,
               'plan_sha256': args.plan_sha256, 'cache': str(CACHE),
               'created_utc': datetime.now(timezone.utc).isoformat(), 'resources_before': before,
               'entries': entries, 'network_application_body_read_upper_bound': 125011,
               'network_cap': 192*1024, 'private_cap': 2*MIB,
               'automatic_retry': False, 'source_imports_or_rate_calls': 0}
    try:
        opener = urllib.request.build_opener(NoRedirect()).open
        for row in SOURCES:
            authenticate()
            resources()
            body, headers = fetch(row, opener)
            destination = CACHE / row['filename']
            write_exclusive(destination, body)
            entries.append(dict(row, path=str(destination), headers=headers,
                                mode=oct(destination.stat().st_mode & 0o777)))
        # Static XML inspection occurs only after BOTH publisher pins pass.
        summary = static_summary((CACHE / SOURCES[0]['filename']).read_bytes())
        write_exclusive(CACHE / 'structure.json', (json.dumps(summary, indent=2) + '\n').encode())
        for row in entries: verify_body(Path(row['path']).read_bytes(), row)
        authenticate()
        receipt.update(passed=True, resources_after=resources(), structure=summary)
    except Exception as error:
        receipt['error'] = type(error).__name__ + ': ' + str(error)
        try: authenticate()
        except Exception as changed: receipt['post_auth_error'] = str(changed)
    body = (json.dumps(receipt, indent=2, allow_nan=False) + '\n').encode()
    if len(body) > 8192: raise ValueError('Compact receipt exceeds8192 bytes')
    write_exclusive(output, body)
    print(json.dumps({'passed': receipt['passed'], 'receipt': str(output), 'sha256': sha(output)}))
    if not receipt['passed']: raise SystemExit(1)


if __name__ == '__main__': main()
