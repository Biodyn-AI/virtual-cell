import gzip

import numpy as np
import pytest

from scripts.groups1124 import count_table, enroll


def test_transport_mixed_identifier_and_omission(tmp_path):
    path = tmp_path / "toy.csv.gz"
    with gzip.open(path, "wt") as stream:
        stream.write("gene,x,y\nENSG1.2,1,2\n2,3,4\nENSG3.1,5,6\nENSG3.2,7,8\nunknown,9,10\n")
    genes, matrix = count_table(path, 2, {"ENSG1": "A", "2": "B", "ENSG3": "C"})
    assert genes == ["A", "B"]
    np.testing.assert_equal(matrix, [[1, 3], [2, 4]])


@pytest.mark.parametrize(
    "bad", ["id\tx\tx\n1\t1\t2\n", "id\t\tz\n1\t1\t2\n", "id\tx\ty\n1\t1\t-1\n", "id\tx\ty\n1\t1\tNA\n"]
)
def test_bad_structure_or_counts(tmp_path, bad):
    path = tmp_path / "toy.tsv.gz"
    with gzip.open(path, "wt") as stream:
        stream.write(bad)
    with pytest.raises(ValueError):
        count_table(path, 2, {"1": "A"})


def test_archive_must_cover_registered_files_once():
    sources = {
        "GSE77460": {
            "listed_samples": 36,
            "files": [{"file": "sample_EMP-a.tsv.gz"}, {"file": "sample_iPrEC-b.tsv.gz"}],
        }
    }
    roster = [("GSE77460", "_EMP-", "EMP", 18), ("GSE77460", "_iPrEC-", "iPrEC", 18)]
    items = list(enroll(sources, roster))
    assert [row[0] for row in items] == ["GSE77460_EMP", "GSE77460_iPrEC"]
    with pytest.raises(ValueError):
        list(enroll(sources, roster[:1]))
    with pytest.raises(ValueError):
        list(enroll(sources, [roster[0], roster[0]]))
