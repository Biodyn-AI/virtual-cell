"""Metadata-window tests: response members must remain inaccessible."""
import importlib.util
import io
from pathlib import Path
import struct
import zipfile

import pytest

SPEC = importlib.util.spec_from_file_location('hillis_metadata', Path(__file__).parents[1] / 'scripts/inspect_hillis_archive_metadata_v1.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def fixture():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('example/response.csv', b'reserved numeric outcomes must not be read')
    return buffer.getvalue()


def test_exact_directory_window_lists_names_without_opening_a_member(monkeypatch):
    body = fixture()
    start, end, count = MODULE.footer_bounds(body[-22:], len(body))
    assert end == len(body) - 1 and count == 1 and start > 0
    def forbidden(*args, **kwargs):
        raise AssertionError('Archive member access is forbidden')
    monkeypatch.setattr(zipfile.ZipFile, 'open', forbidden)
    rows = MODULE.directory_metadata(body[start:], start, len(body), count)
    assert len(rows) == 1 and rows[0]['name'] == 'example/response.csv'
    assert rows[0]['uncompressed_bytes'] == 42


@pytest.mark.parametrize('field,value', [(0, b'bad!'), (1, 1), (2, 1), (3, 2),
                                       (4, 65535), (5, 131072), (6, 0), (7, 1)])
def test_unsupported_or_inconsistent_footer_rejects_before_directory_read(field, value):
    body = fixture()
    values = list(struct.unpack('<4s4H2LH', body[-22:]))
    values[field] = value
    with pytest.raises(ValueError):
        MODULE.footer_bounds(struct.pack('<4s4H2LH', *values), len(body))


def test_missing_prefix_cannot_be_used_to_open_a_response_member():
    body = fixture()
    start, _, _ = MODULE.footer_bounds(body[-22:], len(body))
    from vhcell.archive_window import ArchiveWindow
    with zipfile.ZipFile(ArchiveWindow(body[start:], offset=start, total_size=len(body))) as archive:
        with pytest.raises(ValueError, match='outside'):
            archive.read('example/response.csv')
