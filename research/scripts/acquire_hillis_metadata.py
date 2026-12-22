"""One authorized private OSF acquisition; only four selected members may open."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

from vhcell.hillis_archive import read_declared_body, select_verified_members, csv_header

ROOT = Path('/home/ubuntu/virtual-human-cell')
URL = 'https://osf.io/download/x54zv/'
SIZE = 1645999
SHA = 'cadf79f52f67b71939650efebb44551dda9c32b8a894b1b15e06b3152e2e00a1'
PREFIX = '03_Figure_3/B/'
ALLOWED = {PREFIX+'00_Polar_Metabolomics_Analyis.Rmd': 36015,
           PREFIX+'00_packages.R': 378,
           PREFIX+'01_data_input/ALH210325_metadata.csv': 1355,
           PREFIX+'01_data_input/ALH210326_metadata.csv': 1355}
CAP = 4*1024**2


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class NoAutomaticRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, newurl):
        return None  # Avoid urllib's unmetered draining of redirect bodies.


def main():
    os.umask(0o077); os.sched_setaffinity(0, {0})
    result = ROOT/'results/hillis_protocol_source_acquisition_v1.json'
    journal = ROOT/'results/hillis_protocol_source_attempt_v1.json'
    if result.exists() or journal.exists(): raise ValueError('Once-only fresh acquisition paths required')
    total = sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    if total+3*1024**2+256*1024 >= 1024**3: raise ValueError('Project cap/future reserve')
    if min(shutil.disk_usage(ROOT).free, shutil.disk_usage('/run/user/1000').free) < 1024**3+8*1024**2:
        raise ValueError('Filesystem/private RAM floor')
    available = next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
    if available < 6*1024**3: raise ValueError('Available-memory floor')
    private = Path(tempfile.mkdtemp(prefix='vhcell-hillis-protocol-', dir='/run/user/1000')); private.chmod(0o700)
    started = time.monotonic(); meter = {'received': 0}; records = []; selected = {}; failure = None
    facts = {'private_prefix': str(private), 'canonical_url': URL, 'expected_bytes': SIZE,
             'publisher_SHA256': SHA, 'application_response_body_bytes': 0, 'requests': records,
             'selected_members_opened': [], 'authorized_member_open_attempts': [], 'data_rows_parsed': 0}
    def progress():
        facts['application_response_body_bytes'] = meter['received']
        body = (json.dumps(facts, indent=2)+'\n').encode()
        if len(body) > 16384: raise ValueError('Progress telemetry cap')
        temporary = journal.with_suffix('.tmp'); temporary.write_bytes(body); temporary.replace(journal)
        if time.monotonic()-started > 170: raise TimeoutError('One-pass acquisition deadline')
    progress(); print(json.dumps({'private_prefix': str(private), 'acquisition_attempt': 1}), flush=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoAutomaticRedirect())
    address = URL; seen = set(); archive = private/'03_Figure_3.zip'
    try:
        for number in range(6):
            if address in seen or urllib.parse.urlsplit(address).scheme != 'https': raise ValueError('Redirect loop/non-HTTPS source')
            seen.add(address)
            request = urllib.request.Request(address, headers={'User-Agent': 'vhcell-metadata-research/1.0', 'Accept-Encoding': 'identity'})
            try: response = opener.open(request, timeout=20)
            except urllib.error.HTTPError as error: response = error
            with response:
                status = response.code; raw_length = response.headers.get('Content-Length')
                entry = {'origin_and_path': urllib.parse.urlunsplit((*urllib.parse.urlsplit(address)[:3], '', '')),
                         'status': status, 'declared_bytes': raw_length, 'body_bytes_before': meter['received']}
                records.append(entry); progress()
                if raw_length is None: raise ValueError('Content-Length required for strict response-body metering')
                length = int(raw_length)
                if response.headers.get('Content-Encoding', 'identity') not in ('', 'identity'): raise ValueError('Unexpected HTTP content encoding')
                if status in (301, 302, 303, 307, 308):
                    if length > 65536: raise ValueError('Redirect body metadata cap')
                    entry['SHA256'] = read_declared_body(response, length, io.BytesIO(), meter, CAP, progress)
                    location = response.headers.get('Location')
                    if not location: raise ValueError('Missing redirect location')
                    address = urllib.parse.urljoin(address, location); progress(); continue
                if status != 200:
                    if length <= 65536: entry['SHA256'] = read_declared_body(response, length, io.BytesIO(), meter, CAP, progress)
                    raise ValueError('Source HTTP status '+str(status))
                if length != SIZE: raise ValueError('Publisher whole-archive size/header differs')
                with archive.open('xb') as sink: entry['SHA256'] = read_declared_body(response, length, sink, meter, CAP, progress)
                if entry['SHA256'] != SHA: raise ValueError('Publisher whole-archive hash differs')
                def before_member(name):
                    facts['authorized_member_open_attempts'].append(name); progress()
                selected = select_verified_members(archive, SIZE, SHA, ALLOWED, before_member)
                facts['whole_archive_SHA256_verified'] = True
                directory = private/'selected'; directory.mkdir(mode=0o700)
                member_records = []
                for name, body in selected.items():
                    target = directory/Path(name).name; target.write_bytes(body); target.chmod(0o600)
                    row = {'member': name, 'private_path': str(target), 'bytes': len(body), 'SHA256': sha(target)}
                    if name.endswith('.csv'):
                        try: row['header'] = csv_header(body)
                        except ValueError as error: row['header_error_rows_still_closed'] = str(error)
                    member_records.append(row)
                facts['selected_members_opened'] = member_records; progress(); break
        else: raise ValueError('Redirect count cap')
        if not facts.get('whole_archive_SHA256_verified') or len(selected) != 4: raise ValueError('Incomplete source authentication/whitelist')
    except BaseException as error:
        failure = {'type': type(error).__name__, 'message': str(error)}
    facts.update(passed=failure is None, failure=failure, wall_seconds=time.monotonic()-started,
                 archive_private_path=str(archive) if archive.exists() else None,
                 compressed_outcomes_retained=bool(facts.get('whole_archive_SHA256_verified')), nonwhitelisted_members_opened=0,
                 source_execution_or_R_install_calls=0, reuse_grant='Unresolved; no adopted or redistributed source code.',
                 source_code_SHA256={str(Path(__file__).relative_to(ROOT)): sha(__file__),
                     'src/vhcell/hillis_archive.py': sha(ROOT/'src/vhcell/hillis_archive.py')})
    if archive.exists(): facts['retained_archive_bytes'] = archive.stat().st_size; facts['retained_archive_SHA256'] = sha(archive)
    if sum(p.stat().st_size for p in private.rglob('*') if p.is_file()) > 8*1024**2: raise ValueError('Private retained-byte cap')
    encoded = (json.dumps(facts, indent=2)+'\n').encode()
    if len(encoded) > 24576: raise ValueError('Compact acquisition receipt cap')
    with result.open('xb') as stream: stream.write(encoded)
    print(json.dumps({'passed': failure is None, 'receipt': str(result), 'SHA256': sha(result),
                      'headers': [x for x in facts['selected_members_opened'] if x['member'].endswith('.csv')]}), flush=True)
    if failure: raise SystemExit(1)


if __name__ == '__main__': main()
