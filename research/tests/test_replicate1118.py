import numpy as np
import pytest

from scripts.replicate1118 import occurrences, pairs, matrices, paired_ridge, symbol_map, collapse


def test_repeated_key_and_pair_order_only():
    labels = ['a', 'b', 'c', 'c', 'b', 'c', 'a', 'DMSO_0_24', 'DMSO_0_24', 'd']
    np.testing.assert_equal(occurrences(labels), [[0, 6], [1, 4]])
    table = pairs(['a', 'a', 'b', 'b', 'c', 'c', 'c'], [2, 1, 1, 1, 1, 2, 2])
    np.testing.assert_equal(table, [[1, 0]])


def test_prediction_targets_the_other_replicate():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(17, 4))
    b = rng.normal(size=(17, 4))
    first = np.column_stack([a, -a])
    second = np.column_stack([b, a])
    cov = matrices(first, second)
    aa, ab, same = cov
    x = np.vstack([a, b])
    y = np.vstack([a, -a])
    factor = 4 / np.sum(x**2)
    np.testing.assert_allclose(aa, factor*x.T@x)
    np.testing.assert_allclose(ab, factor*x.T@y)
    np.testing.assert_allclose(same, factor*x.T@np.vstack([-a, a]))
    visible = np.array([[0.5, 0.1, np.nan, 0.7]])
    idx = np.array([0, 1, 3])
    expected = visible[:, idx] @ np.linalg.solve(aa[np.ix_(idx, idx)] + .2*np.eye(3), ab[idx])
    np.testing.assert_allclose(paired_ridge(cov, visible)['cross_0.2'], expected)


def test_ambiguous_mappings_excluded_and_no_averaging_duplicates(tmp_path):
    file = tmp_path / 'genes'
    file.write_text('symbol\tentrez_id\tstatus\nA\t1\tApproved\nB\t2\tApproved\n'
                    'C\t2\tApproved\nOld\t1\tWithdrawn\nD\t3\tApproved\n')
    assert symbol_map(file) == {'1': 'A', '3': 'D'}
    with pytest.raises(ValueError):
        collapse(['1', '1'], {'1': 'A'})
    assert collapse(['1', '2'], {'1': 'A'}) == ['A', 'id:2']


def test_external_pair_reference_is_separated_by_bank(tmp_path):
    import gzip
    from scripts.apply1118 import paired_table
    file = tmp_path / 'x.gz'
    def write(last):
        with gzip.open(file, 'wt') as stream:
            stream.write('sample;1;2;3\nA;2;9;10\nB;1;4;15\nB;8;2;10\n')
            stream.write(f'A;4;{last};10\nDMSO_0_24;1;2;8\n')
    write(3)
    lookup = {'1': 'visible', '2': 'held'}
    full, count, repeats = paired_table(file, lookup, ['visible', 'held'])
    assert count == 5 and repeats == 0 and full.shape == (2, 2, 2)
    np.testing.assert_allclose(full[0, 0, 0], np.log2(1 + 1e4 * 2/10) - np.log2(1 + 1e4 * 3/25))
    write(777)
    alternative, _, _ = paired_table(file, lookup, ['visible', 'held'])
    np.testing.assert_equal(full[:, :, 0], alternative[:, :, 0])
    np.testing.assert_equal(full[0], alternative[0])
    assert not np.array_equal(full[1], alternative[1])
