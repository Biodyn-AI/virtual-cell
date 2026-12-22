import gzip

import numpy as np
import pytest

from scripts.groups1114 import dense_sums, sparse_sums, contrast


def test_sparse_and_dense_summaries_exclude_unassigned_and_technical_counts(tmp_path):
    matrix = np.array([[1, 3, 5, 6], [3, 2, 1, 1], [10, 20, 15, 17], [12, 4, 5, 6]])
    genes = ['a', 'b', 'c', 'd']
    group = np.array([0, 0, 1, -1])
    direct = np.vstack([matrix[:, :2].sum(1), matrix[:, 2]])
    dense = tmp_path / 'counts.csv.gz'
    with gzip.open(dense, 'wt') as f:
        f.write('w,x,y,z\n')
        for gene, row in zip(genes, matrix):
            f.write(gene + ',' + ','.join(map(str, row)) + '\n')
    names, counts = dense_sums(dense, ['w', 'x', 'y', 'z'], group)
    assert names == genes
    np.testing.assert_equal(counts, direct)
    sparse = tmp_path / 'matrix.mtx.gz'
    with gzip.open(sparse, 'wt') as f:
        f.write('%%MatrixMarket matrix coordinate integer general\n% comment\n5 4 17\n')
        for (i, j), n in np.ndenumerate(matrix):
            f.write(f'{i+1} {j+1} {n}\n')
        f.write('5 1 800000\n')
    np.testing.assert_equal(sparse_sums(sparse, np.array([0, 1, 2, 3, -1]), group), direct)
    with pytest.raises(ValueError):
        dense_sums(dense, ['x', 'w', 'y', 'z'], group)


def test_normalization_keeps_small_groups_in_reference_only_and_hides_targets():
    mat = np.array([[20, 11, 10, 5], [30, 2, 30, 10], [1, 2, 5, 3]], dtype=float)
    panel = ['a', 'missing', 'b', 'c']
    genes = ['a', 'b', 'c', 'background']
    out = contrast(mat, genes, panel, np.array([True, True, False]))
    assert out.shape == (2, 4) and np.isnan(out[:, 1]).all()
    np.testing.assert_allclose(out[0, 0], np.log2(1 + 1e4*20/5) - np.log2(1 + 1e4*51/18))
    mat[:, 1:3] *= 10000.
    alt = contrast(mat, genes, panel, np.array([True, True, False]))
    np.testing.assert_equal(out[:, :2], alt[:, :2])
    with pytest.raises(ValueError):
        contrast(mat[:, :3], genes[:3], panel, np.ones(3, dtype=bool))


def test_duplicate_target_is_neither_a_measurement_nor_background():
    panel = ['a', 'b']
    mat = np.array([[20, 2, 3, 5], [30, 8, 8, 6]])
    out = contrast(mat, ['a', 'b', 'b', 'd'], panel, np.ones(2, dtype=bool))
    assert np.isnan(out[:, 1]).all()
    np.testing.assert_allclose(out[0, 0], np.log2(1 + 1e4*20/5) - np.log2(1 + 1e4*50/11))
