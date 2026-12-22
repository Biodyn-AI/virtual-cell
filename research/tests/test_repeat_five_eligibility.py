"""Blinded technical checks for admitting an assay acquisition."""
import hashlib
import h5py
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from scripts import repeat_five_eligibility as screen


def test_disallowed_measurements_never_selected(tmp_path, monkeypatch):
    x = np.array([[0, -21, 4], [5, -12, 9], [0, -20, 0], [1, 0, 0]], dtype=np.int32)
    matrix = csr_matrix(x)
    allowed = np.flatnonzero(matrix.indices != 1)
    requested = []
    actual = screen.at_offsets
    def spy(ds, offset):
        assert np.isin(offset, allowed).all()
        requested.extend(offset)
        return actual(ds, offset)
    monkeypatch.setattr(screen, 'at_offsets', spy)
    with h5py.File(tmp_path/'sparse.h5', 'w') as f:
        for k in ('indptr', 'indices', 'data'):
            f.create_dataset(k, data=getattr(matrix, k), compression='gzip')
        counts = screen.visible_counts(f, 4, 3, [('CD279', 2), ('CD3', 0)], block=3)
        np.testing.assert_array_equal(counts, x[:, [2, 0]])
        assert sorted(requested) == allowed.tolist()
        for bad in ([('CD4', 1)], [('CD45RO', 2)], [('CD25', 2), ('CD3', 2)], [('Hash', -1)]):
            with pytest.raises(ValueError):
                screen.visible_counts(f, 4, 3, bad)


def test_missing_or_duplicate_indicators_are_rejected(tmp_path):
    with h5py.File(tmp_path/'data.h5', 'w') as f:
        f.create_dataset('indptr', data=[0, 3, 3])
        f.create_dataset('indices', data=[1, 0, 1])
        f.create_dataset('data', data=[2, 2, 3])
        with pytest.raises(ValueError):
            screen.visible_counts(f, 2, 2, [('CD3', 1)], block=1)
        with pytest.raises(ValueError):
            screen.visible_counts(f, 3, 2, [('CD3', 1)])


def test_hash_assignment_uses_all_codes_and_rejects_ambiguous_pairs():
    h = np.array([[20, 20, 1, 2], [15, 15, 0, 4], [40, 4, 12, 0], [9, 9, 0, 0],
                  [40, 12, 12, 0], [2, 38, 42, 0], [20, 0, 0, 23], [0, 0, 0, 0]])
    pairs = [(0, 1), (2, 0), (1, 2)]
    selected, clear = screen.assign(h, pairs)
    np.testing.assert_array_equal(selected, [0, 0, -1, -1, -1, 2, -1, -1])
    np.testing.assert_array_equal(clear, [1, 1, 0, 0, 0, 1, 1, 0])
    strict, _ = screen.assign(h, pairs, strict=True)
    np.testing.assert_array_equal(strict, [0, -1, -1, -1, -1, 2, -1, -1])
    with pytest.raises(ValueError):
        screen.assign(h, pairs+[(1, 0)])


def test_many_small_tags_can_fail_pair_fraction():
    h = np.array([[15, 15, 4, 4, 4, 4, 4], [15, 15, 4, 4, 4, 0, 0]])
    picked, _ = screen.assign(h, [(0, 1)])
    np.testing.assert_array_equal(picked, [-1, 0])


def test_lanes_and_bridge_specimens():
    rows = [('A', 'a', '1'), ('A', 'b', '1'), ('B', 'c', '1'),
            ('B', 'c', '2'), ('D', 'd', '3')]
    selected = screen.specimens(rows)
    assert selected == screen.specimens(rows[::-1])
    key = min(['a', 'b'], key=lambda k: hashlib.sha256(('364/'+k).encode()).digest())
    assert selected == {('1', key), ('3', 'd')}


def test_massachusetts_assignment_precedes_visibility():
    # The unmeasured row in group 2 still excludes the entire first person.
    person = [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4]
    sample = [0, 0, 0, 1, 1, 2, 3, 4, 4, 5, 5, 5]
    channel = [1, 1, 2, 1, 1, 2, 2, 2, -1, 4, 4, 4]
    measured = [1, 1, 0]+[1]*9
    visible = [1]*11+[0]
    groups = screen.massachusetts(person, sample, channel, measured, visible, minimum=2)
    assert groups == [1, 1]
    assert screen.massachusetts(person, sample, channel, measured, visible, minimum=3) == []
