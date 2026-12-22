"""Fetch public assay files with publisher integrity checks, without reading any measurement rows."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import time
from zipfile import ZipFile

import requests


COUNTS = dict(ring=27, ddr=1, targeted=1, resistance=1, coread=4, pdac=6, chk1=1)


def check(path, size, md5, sha256=None):
    if path.stat().st_size != size:
        raise ValueError("Wrong length")
    with path.open('rb') as f:
        actual = hashlib.file_digest(f, 'sha256').hexdigest()
    with path.open('rb') as f:
        original = hashlib.file_digest(f, 'md5').hexdigest()
    if md5 != original or sha256 and sha256 != actual:
        raise ValueError("Invalid publisher checksum")
    return actual


def inspect(path):
    if path.suffix == '.xlsx':
        with ZipFile(path) as book:
            return dict(worksheets=sum(bool(re.fullmatch('xl/worksheets/sheet[0-9]+.xml', name))
                                       for name in book.namelist()))
    if path.suffix == '.zip':
        with ZipFile(path) as archive:
            return dict(members=[dict(name=i.filename, bytes=i.file_size) for i in archive.infolist()])
    if path.suffix not in {'.csv', '.tsv'}:
        raise ValueError("Unexpected file type")
    # Limit text to a single physical header. Suppress numeric or unrecognized headers.
    with path.open('rb') as f:
        raw = f.readline(4096)
    if raw.endswith(b'\n'):
        fields = next(csv.reader([raw.decode('utf-8-sig').strip()], delimiter='\t' if b'\t' in raw else ','))
        if len(fields) >= 2 and all(re.fullmatch('[.]?[A-Za-z_][A-Za-z0-9_ .%/()+-]{0,80}|', x) for x in fields):
            return dict(columns=fields)
    return dict(columns=None)


def metadata(session, url):
    response = session.get(url, timeout=30)
    response.raise_for_status()
    return response.json()


def catalog(session, study):
    if study == 'ring':
        api = 'https://zenodo.org/api/records/16909668'
        record = metadata(session, api)
        if record['metadata']['access_right'] != 'open' or len(record['files']) != 27:
            raise ValueError('Unexpected public release')
        for f in record['files']:
            yield dict(api=api, doi=record['doi'], license=record['metadata']['license']['id'],
                       name=f['key'], size=f['size'], md5=f['checksum'].split(':')[1], url=f['links']['self'])
    elif study == 'pdac':
        # EV1–3 and EV5–7 cover compound data, screen, doses and 72 h imaging arms.
        base = 'https://pmc-oa-opendata.s3.amazonaws.com/PMC11876601.1/'
        for i in [3, 4, 5, 7, 8, 9]:
            name = f'44320_2025_85_MOESM{i}_ESM.xlsx'
            response = session.head(base + name, timeout=30)
            response.raise_for_status()
            etag = response.headers['ETag'].strip('"')
            if not re.fullmatch('[0-9a-f]{32}', etag):
                raise ValueError('Require single part ETag')
            yield dict(api=base+'PMC11876601.1.xml', doi='10.1038/s44320-025-00085-6',
                       license='CC BY 4.0 (article)', name=name, size=int(response.headers['Content-Length']),
                       url=base+name, md5=etag, checksum_origin='object ETag verified against MD5')
    elif study == 'ddr':
        node = 'https://api.osf.io/v2/nodes/8hbsx/'
        project = metadata(session, node)
        if not project['data']['attributes']['public']:
            raise ValueError('Private project')
        license_url = project['data']['relationships']['license']['links']['related']['href']
        license_name = metadata(session, license_url)['data']['attributes']['name']
        api = node + 'files/osfstorage/'
        record, = (r for r in metadata(session, api)['data'] if r['id'] == '6493905467aff80602edfd75')
        f = record['attributes']
        yield dict(api=api, license=license_name, license_url=license_url, name=f['name'],
                   size=f['size'], url=record['links']['download'], **f['extra']['hashes'])
    else:
        article, files = {'targeted': (9810701, {17602673}), 'resistance': (19067246, {33897095}),
                          'chk1': (19944375, {35473851}),
                          'coread': (5099959, {8652439, 8652442, 8696239, 8696242})}[study]
        api = f'https://api.figshare.com/v2/articles/{article}/versions/1'
        record = metadata(session, api)
        if record['is_embargoed'] or record['is_confidential'] or not record['is_public']:
            raise ValueError("Release unavailable")
        license_url = 'https://api.datacite.org/dois/' + record['doi']
        rights = metadata(session, license_url)['data']['attributes']['rightsList']
        if {f['id'] for f in record['files']} != files:
            raise ValueError('File roster changed')
        for f in record['files']:
            yield dict(api=api, doi=record['doi'], license=rights[0]['rights'], license_url=license_url,
                       name=f['name'], size=f['size'], url=f['download_url'], md5=f['computed_md5'])


def acquire(session, root, study):
    folder = root / study
    folder.mkdir(exist_ok=True)
    records = list(catalog(session, study))
    for f in records:
        if Path(f['name']).name != f['name'] or not 0 < f['size'] < 50_000_000 or not f['url'].startswith('https://'):
            raise ValueError('Unexpected file')
        path = folder / f['name']
        if not path.exists():
            with session.get(f['url'], stream=True, timeout=45) as r:
                r.raise_for_status()
                with tempfile.NamedTemporaryFile(dir=folder) as temp:
                    for part in r.iter_content(256 * 1024):
                        temp.write(part)
                        if temp.tell() > f['size']:
                            raise ValueError('Unexpected file size')
                    temp.flush()
                    check(Path(temp.name), f['size'], f['md5'], f.get('sha256'))
                    path.hardlink_to(temp.name)
            time.sleep(.45)
        f['local_sha256'] = check(path, f['size'], f['md5'], f.get('sha256'))
        f['structure'] = inspect(path)
        f['received_utc'] = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
        print(study, f['name'], f['size'], f['local_sha256'])
    with (folder / 'receipt.json').open('x') as out:
        json.dump(records, out, indent=2)
        out.write('\n')


def verify(folder, count):
    receipt = folder / 'receipt.json'
    records = json.loads(receipt.read_bytes())
    names = {r['name'] for r in records}
    if len(records) != count or len(names) != count or {p.name for p in folder.iterdir()} != names | {'receipt.json'}:
        raise ValueError('Inventory mismatch')
    for r in records:
        p = folder / r['name']
        if p.is_symlink() or check(p, r['size'], r['md5'], r.get('sha256')) != r['local_sha256']:
            raise ValueError('Local digest mismatch')
        # The first download suppressed dot-prefixed cell-line assay column headings.
        structure = inspect(p)
        if structure != r['structure']:
            if r['name'] != 'DDR_dose_response_matrix.tsv' or r['structure'] != {'columns': None}:
                raise ValueError('Technical metadata mismatch')
            r['structure'] = structure
    return dict(files=records, size=sum(r['size'] for r in records),
                receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest())


def inventory(root):
    studies = {k:verify(root/k, n) for k,n in COUNTS.items()}
    digests = {f['local_sha256'] for s in studies.values() for f in s['files']}
    return dict(study=1108, role='sealed candidates', collections=studies, unique_files=len(digests),
                total_files=sum(COUNTS.values()), total_bytes=sum(s['size'] for s in studies.values()))


if __name__ == '__main__':
    if sys.argv[2:] == ['--verify']:
        print(json.dumps(inventory(Path(sys.argv[1])), indent=2))
    else:
        with requests.Session() as client:
            for study_name in sys.argv[2:] or COUNTS:
                acquire(client, Path(sys.argv[1]), study_name)
