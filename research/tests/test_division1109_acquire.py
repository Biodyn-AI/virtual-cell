import hashlib
from io import BytesIO
from zipfile import ZipFile

import pytest

from scripts import division1109_acquire as acquire


def test_stream_requires_exact_length_and_checksum(tmp_path):
    payload = b"synthetic"
    fingerprint = hashlib.md5(payload).hexdigest()
    filename = tmp_path / "source"
    for size, checksum in [(8, fingerprint), (10, fingerprint), (9, '0' * 32)]:
        with pytest.raises(ValueError):
            acquire.save([payload], filename, size, checksum)
        assert not filename.exists()
    assert acquire.save([payload[:3], payload[3:]], filename, 9, fingerprint) == hashlib.sha256(payload).hexdigest()
    with pytest.raises(FileExistsError):
        acquire.save([payload], filename, 9, fingerprint)


def test_archive_manifest_never_opens_members(monkeypatch):
    stream = BytesIO()
    with ZipFile(stream, 'w') as archive:
        archive.writestr('folder/test.bin', b'sample')
    with ZipFile(stream) as archive:
        monkeypatch.setattr(archive, 'open', lambda *args: pytest.fail('read member'))
        record, = acquire.manifest(archive)
        assert record['name'] == 'folder/test.bin'
        assert record['bytes'] == 6


def test_forbid_nonassigned_files():
    with pytest.raises(ValueError):
        acquire.source({}, '19026908', 'DIC-C2DH_HeLa_dataset.zip')


def test_pick_one_spot_per_arm_and_replicate():
    names = ['A/R1/z-spots.csv', 'A/R1/a-spots.csv', 'A/R2/b-spots.csv', 'A/R2/b-tracks.csv', 'B/R1/m.xml']
    assert acquire.pick(names) == ['A/R1/a-spots.csv', 'A/R2/b-spots.csv']


def test_validate_range_before_streaming():
    acquire.check_range(206, 'bytes 4-5/100', 4, 5, 100)
    for code, header in [(200, 'bytes 4-5/100'), (206, 'bytes 4-5/102'), (206, 'bytes 4-6/100')]:
        with pytest.raises(ValueError):
            acquire.check_range(code, header, 4, 5, 100)


def test_checksum_algorithm_is_separate_from_hexadecimal_value():
    key = 'T98G_electrotaxis.zip'
    catalog = dict(id=19026908, doi='example', metadata=dict(license=dict(id='cc-by-4.0'), access_right='open'),
                   files=[dict(key=key, size=1, checksum='md5:' + 'b' * 32)])
    assert acquire.source(catalog, '19026908', key)['md5'] == 'b' * 32


def test_avi_reads_container_not_frames():
    import struct
    head = bytearray(88)
    head[0:4] = b'RIFF'
    head[8:12] = b'AVI '
    head[24:28] = b'avih'
    struct.pack_into('<I', head, 28, 56)
    struct.pack_into('<I', head, 48, 101)
    struct.pack_into('<II', head, 64, 640, 480)
    assert acquire.avi_header(head) == dict(frames=101, width=640, height=480)
    with pytest.raises(ValueError):
        acquire.avi_header(head[1:])


def test_directory_only_replay(tmp_path, monkeypatch):
    """Check all twelve ranges against a synthetic archive without accessing a server."""
    import json
    from zipfile import ZIP_DEFLATED

    stream = BytesIO()
    with ZipFile(stream, 'w', compression=ZIP_DEFLATED) as archive:
        for i in range(12):
            archive.writestr(f'{i}/a-spots.csv', b'synthetic' * 100)
            archive.writestr(f'{i}/b-spots.csv', b'other')
    original = stream.getvalue()
    catalogs = tmp_path / 'catalogs'
    catalogs.mkdir()
    with ZipFile(stream) as archive:
        (catalogs / '10539020-central.bin').write_bytes(original[archive.start_dir:])
    entry = dict(key='Tracks.zip', size=len(original), checksum='md5:' + hashlib.md5(original).hexdigest())
    record = dict(id=10539020, doi='example', metadata=dict(license=dict(id='cc-by-4.0'), access_right='open'),
                  files=[entry])
    (catalogs / '10539020.json').write_text(json.dumps(record))

    def download(url, headers, **options):
        request = headers['Range'].split('=')[1]
        a, b = map(int, request.split('-'))
        response = acquire.requests.Response()
        response.status_code = 206
        response.headers['Content-Range'] = f'bytes {request}/{len(original)}'
        response._content = original[a:b+1]
        response._content_consumed = True
        return response

    monkeypatch.setattr(acquire.requests, 'get', download)
    acquire.subset(tmp_path)
    receipt = json.loads((tmp_path / '10539020/receipt.json').read_bytes())
    assert receipt['available'] == 24
    assert len(receipt['members']) == 12
    assert all(r['content_sha256'] == hashlib.sha256(b'synthetic' * 100).hexdigest() for r in receipt['members'])
