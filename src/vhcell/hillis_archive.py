"""Whole-archive identity precedes every prospectively whitelisted read."""
import csv
import hashlib
import io
from pathlib import Path
import zipfile


def read_declared_body(response, length, sink, meter, cap, progress=None):
    """Read exactly a bounded Content-Length; meter every delivered body byte."""
    if type(length) is not int or length < 0 or meter['received']+length > cap:
        raise ValueError('Declared HTTP response exceeds aggregate body budget')
    remaining = length; checksum = hashlib.sha256()
    while remaining:
        body = response.read(min(65536, remaining))
        if not body: raise ValueError('HTTP response ended before declared length')
        meter['received'] += len(body)
        if len(body) > remaining or meter['received'] > cap:
            raise ValueError('HTTP body exceeded declared or aggregate length')
        sink.write(body); checksum.update(body); remaining -= len(body)
        if progress is not None: progress()
    return checksum.hexdigest()


def select_verified_members(path, expected_bytes, expected_sha256, allowed, on_open=None):
    path = Path(path)
    if path.stat().st_size != expected_bytes:
        raise ValueError('Whole publisher archive size differs')
    checksum = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(65536), b''): checksum.update(block)
    if checksum.hexdigest() != expected_sha256:
        raise ValueError('Whole publisher archive SHA256 differs')
    if not allowed or sum(allowed.values()) > 65536:
        raise ValueError('Bounded prospective source whitelist required')
    selected = {}
    with zipfile.ZipFile(path) as archive:
        for name, length in allowed.items():
            entries = [entry for entry in archive.infolist() if entry.filename == name]
            if (len(entries) != 1 or entries[0].is_dir() or entries[0].file_size != length
                    or entries[0].flag_bits & 1 or entries[0].compress_type not in (0, 8)):
                raise ValueError('Whitelisted member missing, ambiguous or changed: '+name)
        # Validate the complete whitelist before opening even the first member.
        for name, length in allowed.items():
            if on_open is not None: on_open(name)
            with archive.open(name) as handle: body = handle.read(length+1)
            if len(body) != length: raise ValueError('Selected source length differs')
            selected[name] = body  # ZipFile checks the selected member CRC at EOF.
    return selected


def csv_header(body):
    """Decode one physical header only; never parse or return any data row."""
    line = io.BytesIO(body).readline(4097)
    if not line or len(line) > 4096 or b'\x00' in line:
        raise ValueError('Missing or unsupported CSV header')
    try:
        header = next(csv.reader([line.decode('utf-8-sig')], strict=True))
    except (UnicodeError, csv.Error, StopIteration) as error:
        raise ValueError('Unsupported single-line CSV header') from error
    if not header or any(not field for field in header) or len(header) != len(set(header)):
        raise ValueError('Ambiguous header; data rows remain closed: '+repr(header))
    return header
