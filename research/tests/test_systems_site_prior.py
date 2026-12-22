"""Small in-memory authorization, mapping and missingness fixtures for study 673."""
from io import BytesIO, StringIO
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest

from scripts import systems_site_prior as prior


def test_retrieve_one_member_and_verify_crc():
    f = BytesIO()
    with ZipFile(f, "w", ZIP_DEFLATED) as z:
        z.writestr("not-allowed-1", b"unread")
        z.writestr(prior.MEMBER, b"authorized")
        z.writestr("not-allowed-2", b"unread too")
        expected = [dict(name=i.filename, bytes=i.file_size, compressed=i.compress_size)
                    for i in z.infolist()]
        _, wanted, after = z.infolist()
    raw = f.getvalue()
    directory = raw.index(b"PK\1\2")

    def read(offset, n):
        assert offset >= directory or wanted.header_offset <= offset < offset+n <= after.header_offset
        return raw[offset:offset+n]

    assert prior.extract_member(read, len(raw), expected) == b"authorized"
    with pytest.raises(ValueError, match="inventory"):
        prior.extract_member(read, len(raw), expected[1:])
    crc = directory + 46 + len("not-allowed-1") + 16
    raw = raw[:crc] + bytes([raw[crc] ^ 1]) + raw[crc+1:]
    with pytest.raises(ValueError, match="integrity"):
        prior.extract_member(read, len(raw), expected)


def fixture():
    axis = dict(accession=np.array(["P12345", "Q12345", "Q12345"]),
                residue=np.array(["S", "Y", "T"]), position=np.array([34, 45, 28]),
                substrate_gene=np.array([2, 5, 5]))
    csv = ("study,comparison,id,logFC,adj.P.Val\n"
           "unrelated,wild,do not decode,not a number,NA\n")
    for minute in prior.MINUTES:
        csv += f"{prior.STUDY},{minute}min,Q12345_Y45,{-minute/3},invalid\n"
    return axis, csv


def test_reorder_clock_and_preserve_missing_no_significance_or_other_study_filter():
    axis, csv = fixture()
    for site in ("Q12345-2_T28", "Q12345_T28;S29", "Q12345_T29", "Q12345_Y28", "X"):
        csv += f"{prior.STUDY},2min,{site},not a number,0\n"
    csv += f"{prior.STUDY},2min,P12345_S34,0,1\n{prior.STUDY},5min,P12345_S34,NA,0\n"
    arrays, stats = prior.project(StringIO(csv), axis)
    expected = np.full((8, 3), np.nan)
    expected[:, 1] = -np.array(prior.MINUTES) / 3
    expected[1, 0] = 0
    np.testing.assert_equal(arrays["log2fc"], expected)
    np.testing.assert_equal(arrays["complete"], [False, True, False])
    np.testing.assert_equal(arrays["valid"], np.isfinite(expected))
    assert stats["partial"] == 1 and stats["excluded_rows"] == 5
    assert arrays["log2fc"].dtype == np.float64 and arrays["valid"].dtype == bool


@pytest.mark.parametrize("clock,identity,value", [("2min", "Q12345_Y45", "1"),
                                                ("6min", "P12345_S34", "0"),
                                                ("2min", "P12345_S34", "inf")])
def test_forbid_duplicate_mapped_row_unregistered_clock_and_infinite(clock, identity, value):
    axis, csv = fixture()
    with pytest.raises(ValueError):
        prior.project(StringIO(csv+f"{prior.STUDY},{clock},{identity},{value},x\n"), axis)


def test_require_complete_metadata_clocks_and_unique_axis():
    axis, csv = fixture()
    for bad in (csv.replace("logFC", "FC"), csv.replace("adj.P.Val", "logFC"),
                csv.replace(f"{prior.STUDY},1min,", "another,1min,")):
        with pytest.raises(ValueError):
            prior.project(StringIO(bad), axis)
    with pytest.raises(ValueError):
        prior.project(StringIO(csv), {k: v[[0, 0, 1]] for k, v in axis.items()})
