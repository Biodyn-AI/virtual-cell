import gzip
import numpy as np
import pytest

from scripts import protein1128_prepare as prep


def test_reject_ambiguous_marker_codes():
    names = list(reversed(prep.MARKERS))
    assert prep.indices(names, prep.MARKERS) == list(range(10, -1, -1))
    with pytest.raises(ValueError):
        prep.indices(names + ['CD8'], prep.MARKERS)
    with pytest.raises(ValueError):
        prep.indices(['CD86' if k == 'CD8' else k for k in names], prep.MARKERS)


def test_disjoint_draws_and_boundary():
    for length in (0, 895, 896, 1792, 20000):
        a = prep.draws(np.arange(length), 0, 1)
        assert a.shape == (min(4, length // 896), 896)
        assert np.unique(a).size == a.size
        np.testing.assert_array_equal(a, prep.draws(np.arange(length), 0, 1))


def test_table_enforces_integral_counts_and_feature_order(tmp_path):
    path = tmp_path / 'counts.csv.gz'
    with gzip.open(path, 'wt') as f:
        f.write('"","cell_a","cell_b"\n"CD3",1,2\n"CD8",2,4\n')
    observed, indices = prep.table(path, ',', ['CD8', 'CD3'])
    assert indices == [1, 0]
    np.testing.assert_array_equal(observed, [[2, 1], [4, 2]])
    with gzip.open(path, 'wt') as f:
        f.write(',cell_a,cell_b\nCD3,1,1.3\n')
    with pytest.raises(ValueError):
        prep.table(path, ',', ['CD3'])


def test_table_checks_second_label_in_columbia(tmp_path):
    path = tmp_path / 'counts.tsv.gz'
    with gzip.open(path, 'wt') as f:
        f.write('code\tgene\tcell_a\tcell_b\nbook\tanti-human_CD8\t1\t2\n')
    observed, _ = prep.table(path, '\t', ['book'], ['CD8'])
    np.testing.assert_array_equal(observed, [[1], [2]])
    with pytest.raises(ValueError):
        prep.table(path, '\t', ['book'], ['CD86'])
