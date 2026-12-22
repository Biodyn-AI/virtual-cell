import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_perturbation_sources import ZipDirectory, eligible_swiss


def test_each_memory_donor_needs_all_four_unique_qc_passing_physical_samples():
    rows = [
        {
            "subtype": "Mem",
            "donor": "A",
            "time": t,
            "state": state,
            "treatment": "NO",
            "outlier": "0",
            "LFQ.names.H": "LFQ.intensity.H." + state + t,
        }
        for t in ("6", "24")
        for state in ("Act", "Rest")
    ]
    second = [dict(x, donor="B") for x in rows]
    second[-1]["outlier"] = "1"
    assert set(eligible_swiss([*rows, *second])) == {"Mem/A"}
    assert eligible_swiss([*rows, rows[0]]) == {}


def test_range_reader_never_returns_external_bytes_and_can_seek_to_archive_tail():
    body = bytes(range(251)) * 334
    f = ZipDirectory.__new__(ZipDirectory)
    f.cache = {}
    f.position = 0
    f.size = len(body)
    f._block = lambda a, b: body[a : b + 1]
    f.seek(16380)
    assert f.read(12) == body[16380:16392]
    f.seek(-25, 2)
    assert f.read() == body[-25:]
