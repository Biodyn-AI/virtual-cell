"""Study 1109. Acquire opaque Zenodo files and retain technical inventories only."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import zlib
from zipfile import ZipFile

import requests


ASSIGNED = {'19026908': 'T98G_electrotaxis.zip', '10539020': 'Tracks.zip'}


def save(chunks, path, size, md5):
    received = 0
    sha = hashlib.sha256()
    publisher = hashlib.md5()
    if path.exists():
        raise FileExistsError(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        staged = Path(temp.name)
        try:
            for chunk in chunks:
                received += len(chunk)
                if received > size:
                    raise ValueError('oversize')
                temp.write(chunk)
                sha.update(chunk)
                publisher.update(chunk)
            if received != size or publisher.hexdigest() != md5:
                raise ValueError('length or MD5 mismatch')
            temp.close()
            path.hardlink_to(staged)
        finally:
            staged.unlink()
    return sha.hexdigest()


def manifest(archive):
    return [dict(name=i.filename, bytes=i.file_size, compressed=i.compress_size,
                 crc32=f'{i.CRC:08x}') for i in archive.infolist() if not i.is_dir()]


def pick(names):
    selected = {}
    for name in sorted(names):
        if name.endswith('-spots.csv'):
            selected.setdefault(Path(name).parent, name)
    return list(selected.values())


def check_range(code, value, start, end, size):
    if code != 206 or value != f'bytes {start}-{end}/{size}':
        raise ValueError('inexact range')


def subset(folder):
    """Keep the original compressed members and their CRCs, never parse the records."""
    catalog = (folder / 'catalogs/10539020.json').read_bytes()
    record = source(json.loads(catalog), '10539020', 'Tracks.zip')
    record['catalog_sha256'] = hashlib.sha256(catalog).hexdigest()
    record['status'] = 'selected member CRCs verified, full archive MD5 unverified'
    packet = folder / '10539020'
    packet.mkdir(exist_ok=True)
    central = folder / 'catalogs/10539020-central.bin'
    offset = record['size'] - central.stat().st_size
    with ZipFile(central) as archive:
        names = pick(archive.namelist())
        if len(names) != 12:
            raise ValueError('unexpected replicate count')
        selected = []
        for i, name in enumerate(names):
            entry = archive.getinfo(name)
            # A directory-only ZIP reports offsets relative to the downloaded suffix.
            start = offset + entry.header_offset
            end = start + entry.compress_size + 1023
            target = packet / f'{i:02}.deflate'
            if target.exists():
                payload = target.read_bytes()
            else:
                headers = {'Range': f'bytes={start}-{end}'}
                with requests.get(record['url'], headers=headers, stream=True, timeout=(15, 75)) as response:
                    check_range(response.status_code, response.headers.get('Content-Range'), start, end, record['size'])
                    block = response.content
                if block[:4] != b'PK\x03\x04' or entry.compress_type != 8:
                    raise ValueError('unexpected ZIP format')
                n, extra = struct.unpack_from('<HH', block, 26)
                if block[30:30+n].decode() != name:
                    raise ValueError('wrong ZIP member')
                begin = 30 + n + extra
                payload = block[begin:begin+entry.compress_size]
            raw = zlib.decompress(payload, -15)
            if len(payload) != entry.compress_size or len(raw) != entry.file_size or zlib.crc32(raw) != entry.CRC:
                raise ValueError('member verification failed')
            if not target.exists():
                with target.open('xb') as out:
                    out.write(payload)
            selected.append(dict(path=target.name, name=name, bytes=len(raw), compressed=len(payload),
                                 sha256=hashlib.sha256(payload).hexdigest(), crc32=f'{entry.CRC:08x}',
                                 content_sha256=hashlib.sha256(raw).hexdigest(), archive_offset=start))
            print('verified', target.name, flush=True)
        record['members'] = selected
        record['available'] = len([n for n in archive.namelist() if n.endswith('-spots.csv')])
    with (packet / 'receipt.json').open('x') as out:
        json.dump(record, out, indent=2)


def source(catalog, accession, name):
    if name != ASSIGNED.get(accession) or str(catalog['id']) != accession:
        raise ValueError('file outside assignment')
    if catalog['metadata']['license']['id'] != 'cc-by-4.0' or catalog['metadata']['access_right'] != 'open':
        raise ValueError('unexpected terms')
    item, = (i for i in catalog['files'] if i['key'] == name)
    return dict(accession=accession, doi=catalog['doi'], license='CC BY 4.0', file=name,
                url=f'https://zenodo.org/records/{accession}/files/{name}',
                size=item['size'], md5=item['checksum'].removeprefix('md5:'))


def avi_header(head):
    if head[:4] != b'RIFF' or head[8:12] != b'AVI ' or head[24:28] != b'avih' or len(head) < 88:
        raise ValueError('unexpected AVI header')
    fields = struct.unpack_from('<14I', head, 32)
    return dict(frames=fields[4], width=fields[8], height=fields[9])


def wang(folder):
    packet = folder / '1051299'
    packet.mkdir(exist_ok=True)
    catalog = (folder / 'catalogs/f1051299.json').read_bytes()
    article = json.loads(catalog)
    if article['license']['name'] != 'CC BY 4.0' or article['resource_doi'] != '10.1371/journal.pone.0098762':
        raise ValueError('unexpected record')
    records = []
    for k in (1, 2, 3):
        name = f'Video_S{k}.avi'
        item, = (i for i in article['files'] if i['name'] == name)
        doi = article['resource_doi'] + f'.s00{k+2}'
        url = f'https://journals.plos.org/plosone/article/file?type=supplementary&id={doi}'
        path = packet / name
        if not path.exists():
            with requests.get(url, stream=True, timeout=(15, 60)) as response:
                response.raise_for_status()
                save(response.iter_content(2**20), path, item['size'], item['computed_md5'])
        with path.open('rb') as stream:
            header = avi_header(stream.read(88))
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'md5').hexdigest() != item['computed_md5']:
                raise ValueError('incorrect movie')
        with path.open('rb') as stream:
            records.append(dict(header, name=name, doi=doi, url=url, size=path.stat().st_size,
                                md5=item['computed_md5'], sha256=hashlib.file_digest(stream, 'sha256').hexdigest()))
    with (packet / 'receipt.json').open('x') as out:
        json.dump(dict(license='CC BY 4.0', accession=article['id'], files=records,
                       catalog_sha256=hashlib.sha256(catalog).hexdigest(),
                       status='sealed, only AVI headers examined'), out, indent=2)


def acquire(folder, accession):
    name = ASSIGNED[accession]
    catalog = (folder / 'catalogs' / (accession + '.json')).read_bytes()
    record = source(json.loads(catalog), accession, name)
    record['catalog_sha256'] = hashlib.sha256(catalog).hexdigest()
    packet = folder / accession
    packet.mkdir(exist_ok=True)
    file = packet / name
    resumed = packet / 'alternate.part'
    if resumed.exists():
        record['url'] = f'https://zenodo.org/api/records/{accession}/files/{name}/content'
        record['transfer'] = 'curl byte-range resume, publisher MD5 verified'
        with resumed.open('rb') as stream:
            chunks = iter(lambda: stream.read(2**20), b'')
            record['sha256'] = save(chunks, file, record['size'], record['md5'])
    else:
        with requests.get(record['url'], stream=True, timeout=(15, 75)) as response:
            response.raise_for_status()
            record['sha256'] = save(response.iter_content(2**20), file, record['size'], record['md5'])
    with ZipFile(file) as archive:
        members = manifest(archive)
    with (packet / 'members.json').open('x') as out:
        json.dump(members, out)
    record['members'] = len(members)
    record['status'] = 'sealed, only file inventory examined'
    with (packet / 'receipt.json').open('x') as out:
        json.dump(record, out, indent=2)
    print(record)


if __name__ == '__main__':
    if sys.argv[2] == '10539020':
        subset(Path(sys.argv[1]))
    elif sys.argv[2] == '1051299':
        wang(Path(sys.argv[1]))
    else:
        acquire(Path(sys.argv[1]), sys.argv[2])
