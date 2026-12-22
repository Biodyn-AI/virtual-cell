from hashlib import sha256

import pytest

from repeat_turnover_16h_atlas115_raw import acquisition_manifest


def test_stored_native_bytes_require_a_complete_identity(tmp_path):
    source = {'culture': 'C1', 'name': 'F13.mzML', 'bytes': 3}
    path = tmp_path / 'physical/C1/F13.mzML'
    path.parent.mkdir(parents=True)
    assert acquisition_manifest(tmp_path, [source]) is None
    path.write_bytes(b'abc')
    sidecar = path.with_name(path.name + '.sha256')
    digest = sha256(b'abc').hexdigest()
    sidecar.write_text(digest + '\n')
    assert acquisition_manifest(tmp_path, [source]) == {
        'physical/C1/F13.mzML': digest,
        'physical/C1/F13.mzML.sha256': sha256(sidecar.read_bytes()).hexdigest(),
    }
    with pytest.raises(ValueError):
        acquisition_manifest(tmp_path, [source, source])
    path.write_bytes(b'a')
    with pytest.raises(ValueError):
        acquisition_manifest(tmp_path, [source])
