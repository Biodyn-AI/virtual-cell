import io
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from measure_dusp6_pol2_locus import count_tags, read_info


def test_homer_positions_multiplicities_and_fragment_shift():
    rows = (b"\tchr12\t95\t0\t2.5\t49\n"
            b"\tchr12\t100\t1\t1\t50\n"
            b"\tchr12\t109\t0\t3\t50\n"
            b"\tchr12\t110\t1\t4\t50\n")
    counts, total = count_tags(io.BytesIO(rows), {"region": (100, 109)}, 10)
    assert counts == {"tag_start": {"region": 4.0}, "estimated_center": {"region": 6.5}}
    assert total == (4, 10.5)


def test_info_uses_total_tags_instead_of_unique_positions():
    text = b"name\tUnique Positions\tTotal Tags\ngenome\t20\t30.5\nfragmentLengthEstimate=179\t\t\nchr12\t4\t10.5\n"
    assert read_info(text) == (30.5, 179, (4, 10.5))


@pytest.mark.parametrize("row", [b"\tchr12\t101\t2\t1\t50\n", b"\tchr12\t102\t0\tNaN\t49\n"])
def test_invalid_tag_rejected(row):
    with pytest.raises(ValueError):
        count_tags(io.BytesIO(row), {"region": (100, 109)}, 10)
