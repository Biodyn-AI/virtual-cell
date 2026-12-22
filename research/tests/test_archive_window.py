"""Archive metadata windows retain original offsets without a missing prefix."""

import io
import zipfile

import pytest

from vhcell.archive_window import ArchiveWindow


def test_reads_use_original_offsets_and_fail_on_missing_bytes():
    stream = ArchiveWindow(b'34567', offset=3, total_size=10)
    assert stream.seek(3) == 3
    assert stream.read(2) == b'34'
    assert stream.tell() == 5
    assert stream.read(3) == b'567'
    with pytest.raises(ValueError, match='window'):
        stream.read(1)
    stream.seek(0)
    with pytest.raises(ValueError, match='window'):
        stream.read(1)
    assert stream.read(0) == b''
    assert stream.seek(20) == 20
    assert stream.read() == b''


def test_seek_from_end_and_current_position():
    stream = ArchiveWindow(b'6789', offset=6, total_size=10)
    assert stream.seek(-4, 2) == 6
    assert stream.read() == b'6789'
    assert stream.seek(-2, 1) == 8
    assert stream.read(99) == b'89'
    with pytest.raises(ValueError):
        stream.seek(-1)


@pytest.mark.parametrize('kwargs', [
    {'offset': -1, 'total_size': 3},
    {'offset': 2, 'total_size': 3},
    {'offset': True, 'total_size': 3},
    {'offset': 0, 'total_size': 1.5},
])
def test_invalid_window_is_rejected(kwargs):
    with pytest.raises(ValueError):
        ArchiveWindow(b'ab', **kwargs)


@pytest.mark.parametrize('zip64', [False, True])
def test_zip_directory_reads_preserve_absolute_member_offsets(monkeypatch, zip64):
    if zip64:
        monkeypatch.setattr(zipfile, 'ZIP64_LIMIT', 1)
    full = io.BytesIO()
    full.write(b'Uninspected archive prefix\n')
    with zipfile.ZipFile(full, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('model/example.py', 'example source')
    payload = full.getvalue()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        directory_offset = archive.start_dir
        expected = archive.getinfo('model/example.py')
    window = ArchiveWindow(payload[directory_offset:], offset=directory_offset,
                           total_size=len(payload))
    with zipfile.ZipFile(window) as archive:
        actual = archive.getinfo('model/example.py')
        assert actual.header_offset == expected.header_offset
        assert actual.CRC == expected.CRC
        assert actual.file_size == expected.file_size
        # Central-directory access must not imply that member data is present.
        with pytest.raises(ValueError, match='window'):
            archive.read(actual)
