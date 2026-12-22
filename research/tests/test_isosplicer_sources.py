"""Authenticate a selected ZIP member without opening or downloading its archive."""

import hashlib
import importlib.util
from pathlib import Path
import struct
import zlib

import pytest
import vhcell

ROOT = Path(vhcell.__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('isosplicer_extractor', ROOT/'scripts/extract_isosplicer_sources.py')
extractor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(extractor)


def member(content=b'bounded source\n', method=8):
    name = 'isosplicer_code_and_data/Code/isosplicer/model/hook.py'
    compressor = zlib.compressobj(wbits=-15)
    payload = compressor.compress(content)+compressor.flush() if method == 8 else content
    crc = zlib.crc32(content)
    header = struct.pack('<4s5H3I2H', b'PK\x03\x04', 20, 0, method, 0, 0, crc, len(payload), len(content), len(name), 0)
    entry = {'name': name, 'compressed_bytes': len(payload), 'uncompressed_bytes': len(content),
             'CRC32': f'{crc:08x}', 'compression': method, 'flag_bits': 0, 'original_local_header_offset': 100}
    git = {'size': len(content), 'git_blob_sha1': extractor.git_blob_sha1(content)}
    return header, name.encode()+payload, entry, git, content


@pytest.mark.parametrize('method', [0, 8])
def test_exact_local_header_and_blob_identity(method):
    header, rest, entry, git, content = member(method=method)
    assert extractor.member_tail_size(header, entry) == len(rest)
    assert extractor.decode_member(header, rest, entry, git) == content


@pytest.mark.parametrize('field', ['name', 'CRC32', 'compression', 'flag_bits', 'compressed_bytes', 'uncompressed_bytes'])
def test_local_header_must_agree_with_central_directory(field):
    header, rest, entry, git, _ = member()
    entry[field] = 'different' if field == 'name' else ('ffffffff' if field == 'CRC32' else entry[field]+1)
    with pytest.raises(ValueError): extractor.decode_member(header, rest, entry, git)


@pytest.mark.parametrize('corruption', ['crc', 'blob', 'extra', 'truncated', 'deflate_extra', 'expansion'])
def test_member_integrity_and_bounded_inflation(corruption):
    header, rest, entry, git, _ = member()
    if corruption == 'crc': rest = rest[:-1]+bytes([rest[-1]^1])
    if corruption == 'blob': git['git_blob_sha1'] = '0'*40
    if corruption == 'extra': rest += b'junk'
    if corruption == 'truncated': rest = rest[:-1]
    if corruption == 'deflate_extra':
        rest += b'junk'; entry['compressed_bytes'] += 4
        fields = list(struct.unpack('<4s5H3I2H', header)); fields[7] += 4
        header = struct.pack('<4s5H3I2H', *fields)
    if corruption == 'expansion':
        header, rest, entry, git, _ = member(b'x'*10000)
        entry['uncompressed_bytes'] = git['size'] = 1
        fields = list(struct.unpack('<4s5H3I2H', header)); fields[8] = 1
        header = struct.pack('<4s5H3I2H', *fields)
    with pytest.raises(ValueError): extractor.decode_member(header, rest, entry, git)


class Response:
    def __init__(self, status, content_range, content):
        self.status = status; self.headers = {'Content-Range': content_range}; self.content = content; self.reads = 0
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def read(self, limit): self.reads += 1; return self.content[:limit]


@pytest.mark.parametrize('status,header', [(200, None), (206, 'bytes 0-9/100'), (206, 'bytes 10-19/*')])
def test_unhonored_range_is_rejected_before_payload_read(status, header):
    response = Response(status, header, b'unwanted archive')
    with pytest.raises(ValueError):
        extractor.fetch_range('https://example.test/archive', 10, 19, 100, opener=lambda *a, **k: response)
    assert response.reads == 0


@pytest.mark.parametrize('payload', [b'123456789', b'12345678901'])
def test_range_body_requires_exact_length(payload):
    with pytest.raises(ValueError):
        extractor.fetch_range('https://example.test/archive', 10, 19, 100,
                              opener=lambda *a, **k: Response(206, 'bytes 10-19/100', payload))


def test_exact_range_request_and_git_object_hash():
    def opener(request, **kwargs):
        assert request.headers['Range'] == 'bytes=10-19'
        return Response(206, 'bytes 10-19/100', b'0123456789')
    assert extractor.fetch_range('https://example.test/archive', 10, 19, 100, opener=opener) == b'0123456789'
    assert extractor.git_blob_sha1(b'abc') == hashlib.sha1(b'blob 3\0abc').hexdigest()


def test_oversized_single_range_never_reaches_network():
    with pytest.raises(ValueError):
        extractor.fetch_range('https://example.test/archive', 0, extractor.LIMIT, extractor.LIMIT+1,
                              opener=lambda *a, **k: pytest.fail('Oversized request reached the network'))
