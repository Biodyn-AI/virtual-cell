"""One bounded public GET chain for corrected Riz Software S2; no execution."""
import hashlib
from datetime import datetime, timezone
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import shutil
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PARENT = Path('/home/ubuntu/.cache/vhcell-mtor-source-v1')
PRIVATE = PARENT / 'riz2014_software_s2_v1'
OUTPUT = ROOT / 'results/riz_software_s2_access_v1.json'
URL = 'https://journals.plos.org/ploscompbiol/article/file?id=10.1371/journal.pcbi.1003536.s002&type=supplementary'
CAP = 16384  # Includes the sentinel: reaching this length is conservatively incomplete.
PINS = {
    'results/resource_budget_phase_v7.json': 'f2d683eb91173af2595426268eab02f8e72ed84d8c1ef502fe75bfee18e1c2aa',
    'results/human_beta_cell_candidates_v1.json': '2e4b0a656777c2ad7e081e0447ded22fb6b4d3c4d834b5f46ef22d2c63c4965e',
}


def digest(body): return hashlib.sha256(body).hexdigest()


class BodyError(ValueError):
    def __init__(self, message, body):
        super().__init__(message); self.body = body


def read_body(response):
    try: body = response.read(CAP)
    except IncompleteRead as error: raise BodyError('Truncated HTTP response', error.partial[:CAP])
    declared = response.headers.get('Content-Length')
    if len(body) < CAP and declared is not None and int(declared) != len(body):
        raise BodyError('Declared body length mismatch', body)
    return body, len(body) < CAP


def redirect_target(location):
    parsed = urllib.parse.urlsplit(location)
    if parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password or parsed.fragment:
        raise ValueError('Only the exact absolute HTTPS publisher Location is permitted')
    return location


class NoAutomaticRedirect(urllib.request.HTTPRedirectHandler):
    def http_error_302(self, request, response, status, message, headers): return response
    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def fetch(opener, chain=None):
    chain = [] if chain is None else chain
    url = URL
    for index in range(2):
        request = urllib.request.Request(url, headers={'Accept-Encoding': 'identity', 'User-Agent': 'vhcell-source-access'})
        try: response = opener(request, timeout=15)
        except urllib.error.HTTPError as error: response = error
        with response:
            status = response.status
            chain.append({'status': status, 'request_url_sha256': digest(url.encode()),
                          'headers': {k: response.headers.get(k) for k in ['Content-Type', 'Content-Length', 'Content-Encoding']}})
            if status in [301, 302, 303, 307, 308]:
                if index: raise ValueError('Second redirect forbidden; no follow-up request')
                url = redirect_target(response.headers.get('Location', ''))
                chain[-1]['redirect_destination'] = url  # Exact public signed Location, never modified.
                continue  # Redirect bodies are closed unread, so consume zero body budget.
            if response.headers.get('Content-Encoding', 'identity') not in ['identity', '']:
                raise ValueError('Encoded response not supported')
            body, complete = read_body(response)
            return body, complete, chain
    raise ValueError('Unreachable redirect state')


def authenticate():
    for name, expected in PINS.items():
        if digest((ROOT / name).read_bytes()) != expected: raise ValueError('Changed input: ' + name)


def resources():
    paths = [PARENT] + list(PARENT.rglob('*'))
    if any(p.is_symlink() or p.stat().st_uid != os.getuid() for p in paths): raise ValueError('Owned non-symlink cache required')
    logical = sum(p.stat().st_size for p in paths if p.is_file())
    allocated = sum(p.stat().st_blocks * 512 for p in paths)
    project = sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    free = shutil.disk_usage(ROOT).free
    memory = next(int(s.split()[1]) * 1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    # Allow this job and the separately coordinated 242731-byte SBML acquisition.
    if (max(logical, allocated) + 327680 > 2097152 or project + 2097152 + 16384 >= 1073741824
            or free - 2097152 - 327680 <= 1073741824 or memory < 6442450944):
        raise ValueError('v7 cache/project/free/memory bound')
    return dict(cache_logical=logical, cache_allocated=allocated, project=project, root_free=free, MemAvailable=memory)


def main():
    authenticate()
    if OUTPUT.exists() or PRIVATE.exists() or PRIVATE.is_symlink(): raise ValueError('Fresh once-only paths required')
    os.umask(0o077); os.sched_setaffinity(0, {0})
    before = resources(); PRIVATE.mkdir(mode=0o700)
    body = b''; complete = False; chain = []; failure = None
    try:
        opener = urllib.request.build_opener(NoAutomaticRedirect()).open
        body, complete, chain = fetch(opener, chain)
        if not complete: raise ValueError('16KiB cap reached; response not accepted as complete')
        if chain[-1]['status'] != 200: raise ValueError('HTTP status ' + str(chain[-1]['status']))
    except Exception as error:
        body = getattr(error, 'body', body)
        failure = {'type': type(error).__name__, 'message': str(error)}
    target = PRIVATE / 'response.bin'
    with target.open('xb') as stream: stream.write(body)
    # Keep the exact redirect privately; compact receipts expose its digest, not signed query.
    for row in chain:
        if 'redirect_destination' in row:
            destination = row.pop('redirect_destination')
            (PRIVATE / 'redirect_url.txt').write_text(destination)
            row['redirect_destination_sha256'] = digest(destination.encode())
            row['redirect_host'] = urllib.parse.urlsplit(destination).hostname
    try: authenticate(); after = resources()
    except Exception as error:
        after = {'guard_error': str(error)}; failure = failure or {'type': type(error).__name__, 'message': str(error)}
    receipt = {'schema': 'riz_software_s2_access_v1', 'passed': failure is None, 'failure': failure,
        'retrieval_UTC': datetime.now(timezone.utc).isoformat(), 'publisher_url': URL, 'HTTP_chain': chain, 'read_body_bytes': len(body), 'body_cap_including_sentinel': CAP,
        'complete_HTTP_response': complete, 'response_path': str(target), 'response_sha256': digest(body),
        'source_authentication': 'Publisher HTTPS response only; no independent immutable checksum available',
        'full_ODE_identification': 'Requires separate static text audit; HTTP200 alone is insufficient',
        'resources_before': before, 'resources_after': after, 'input_sha256': PINS,
        'producer_sha256': digest(Path(__file__).read_bytes()),
        'test_sha256': digest((ROOT / 'tests/test_riz_software_s2_access.py').read_bytes()),
        'GET_chains': 1, 'automatic_retry': 0, 'model_import_rate_solver_calls': 0}
    encoded = (json.dumps(receipt, separators=(',', ':')) + '\n').encode()
    if len(encoded) > 6144: raise ValueError('Compact receipt cap')
    with OUTPUT.open('xb') as stream: stream.write(encoded)
    print(json.dumps({'passed': receipt['passed'], 'failure': failure, 'bytes': len(body), 'receipt_sha256': digest(encoded)}))
    return int(failure is not None)


if __name__ == '__main__': raise SystemExit(main())
