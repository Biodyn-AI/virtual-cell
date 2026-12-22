import io

import pytest
from repeat_dry_mass_endpoint_audit import york_field


def test_original_frame_check_retains_lost_and_nonpositive_tracks():
    well = io.StringIO(
        "original source\nFrame,Tracking ID,Dry Mass (pg)\n"
        "43,c,0\n1,a,ignored\n3,c,ignored\n2,b,ignored\n41,a,151.5\n"
        "45,z,irrelevant\n"
    )
    rows = york_field(well, {"a": 1, "b": 2, "c": 3})
    assert rows == {
        "a": [151.5, "observed", 1, 0],
        "b": [None, "no_same_track_at_4h", 0, 0],
        "c": [None, "nonpositive_or_missing_mass", 1, 0],
    }


def test_unverified_origin_and_duplicate_4h_are_rejected():
    header = "source\nFrame,Tracking ID,Dry Mass (pg)\n"
    with pytest.raises(ValueError, match="origin"):
        york_field(io.StringIO(header + "1,a,100\n"), {"a": 2})
    with pytest.raises(ValueError, match="Duplicate"):
        york_field(io.StringIO(header + "1,a,100\n41,a,120\n41,a,124\n"), {"a": 1})


@pytest.mark.parametrize("compression", [0, 8])
def test_original_archive_checksum_and_optional_remote_copy_agree(compression):
    import hashlib
    import zipfile
    import zlib

    from repeat_dry_mass_archive_audit import recover_hash

    raw = b"Source\nFrame,Tracking ID,Dry Mass (pg)\n1,a,120\n41,a,151.5\n"
    with io.BytesIO() as member:
        with zipfile.ZipFile(member, "w", compression=compression) as archive:
            archive.writestr("metadata.txt", b"unchanged")
            archive.writestr("field/FullFeatureTable.csv", raw)
        pack = zlib.compressobj(wbits=-15)
        payload = pack.compress(member.getvalue()) + pack.flush()
    copy = io.BytesIO()
    assert recover_hash(io.BytesIO(payload), copy) == (
        "FullFeatureTable.csv",
        hashlib.sha256(raw).hexdigest(),
        len(raw),
    )
    assert copy.getvalue() == raw
