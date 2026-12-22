import numpy as np
import pytest
from scipy.sparse import csr_matrix

from scripts.repeat_surface_transfer_data import Chain, choose, map_panel, project, ANTIGENS


def test_chain_read(tmp_path):
    a, b = tmp_path / 'start', tmp_path / 'rest'
    a.write_bytes(b'abc')
    b.write_bytes(b'defg')
    with Chain(a, b) as f:
        assert f.seek(2) == 2
        assert f.read(4) == b'cdef'
        assert f.seek(-4, 2) == 3
        assert f.read() == b'defg'


def test_antibody_order_and_sparse_projection():
    for site, names in ANTIGENS.items():
        labels = ['CD3', *names[::-1]]
        flags = np.arange(len(labels)) != 0
        assert map_panel(site, labels, flags) == list(range(27, 0, -1))
        with pytest.raises(ValueError):
            map_panel(site, labels, ~flags)
    raw = np.arange(60).reshape(10, 6)
    sparse = csr_matrix(raw)
    group = {'data': sparse.data, 'indices': sparse.indices, 'indptr': sparse.indptr}
    rows, cols = np.array([3, 0, 9]), [2, 1]
    measured = project(group, sparse.shape, rows, cols, chunk=3)
    np.testing.assert_equal(measured, raw[rows][:, cols])


def test_select_largest_and_keep_donor_rows_separate():
    cells = np.array([f'id{x}' for x in range(3100)])
    people = np.repeat(['A', 'B', 'C'], [1900, 900, 300])
    samples = np.repeat(['a', 'b', 'c', 'd'], [900, 1000, 900, 300])
    x = np.ones((3100, 20))
    x[950:960] = 0
    chosen = choose('Cambridge', people, samples, cells, x)
    assert set(chosen) == {'A', 'B'}
    sample, indices = chosen['A']
    assert sample == 'b' and len(set(indices)) == 896
    assert np.all(x[indices] == 1) and np.all(samples[indices] == 'b')
    shuffled = choose('Cambridge', people[::-1], samples[::-1], cells[::-1], x[::-1])
    np.testing.assert_equal(cells[indices], cells[::-1][shuffled['A'][1]])
