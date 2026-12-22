"""Bounded preservation of synthetic owned files only; no model/native code."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

import pytest

from vhcell.isosplicer_raw_archive import archive_raw_files


def test_archive_keeps_exact_payload_hashes_and_originals(tmp_path):
    first=tmp_path/'native.lm';first.write_bytes(b'opaque test bytes')
    second=tmp_path/'engine.json';second.write_text('{"passed":true}\n')
    output=tmp_path/'raw.tar.gz'
    receipt=archive_raw_files(tmp_path,[first,second],output,65536)
    assert receipt['members']==2 and receipt['bytes']==output.stat().st_size
    with tarfile.open(fileobj=io.BytesIO(output.read_bytes()),mode='r:gz') as archive:
        ledger=json.load(archive.extractfile('manifest.json'))
        for name,row in ledger.items():
            payload=archive.extractfile(name).read()
            assert len(payload)==row['bytes'] and hashlib.sha256(payload).hexdigest()==row['SHA256']
            assert payload==(tmp_path/name).read_bytes()


def test_external_or_symlink_files_never_enter_archive(tmp_path):
    prefix=tmp_path/'owned';prefix.mkdir();outside=tmp_path/'outside';outside.write_bytes(b'other')
    link=prefix/'link';link.symlink_to(outside)
    for files in [[outside],[link]]:
        with pytest.raises(ValueError):archive_raw_files(prefix,files,prefix/'raw.tar.gz',65536)


def test_compressed_size_cap_and_fresh_output_are_enforced(tmp_path):
    path=tmp_path/'data';path.write_bytes(bytes(range(256))*100)
    with pytest.raises(ValueError):archive_raw_files(tmp_path,[path],tmp_path/'small.tar.gz',32)
    output=tmp_path/'raw.tar.gz';archive_raw_files(tmp_path,[path],output,65536)
    with pytest.raises(FileExistsError):archive_raw_files(tmp_path,[path],output,65536)
    assert path.stat().st_size==25600
