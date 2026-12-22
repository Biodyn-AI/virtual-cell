"""Only requested sparse entries may be exposed by the held-study reader."""
import h5py
import numpy as np
import pytest
from scipy.sparse import csc_matrix

from scripts.repeat_panel_projection import project


def write(panel, matrix):
    block = csc_matrix(matrix)
    panel['shape'] = matrix.shape
    panel['indptr'] = block.indptr
    panel['indices'] = block.indices
    panel.create_dataset('data', data=block.data, compression='gzip')


def test_projection_selects_by_cell_and_marker_preserving_both_orders(tmp_path):
    matrix = np.array([[3, 0, np.nan, 0], [1, 0, 0, 6], [7, np.inf, -.1, 9]])
    with h5py.File(tmp_path/'panel.h5', 'w') as panel:
        write(panel, matrix)
        np.testing.assert_array_equal(project(panel, [3, 0, 1], [1, 0]), [[6, 0], [1, 3], [0, 0]])
        np.testing.assert_array_equal(project(panel, [1], [1, 0]), [[0, 0]])
        for cells, markers in [([0, 0], [1]), ([1], [1, 1]), ([-1], [1]), ([4], [1]),
                               ([0], [3]), ([1], [2]), ([2], [0]), ([2], [2])]:
            with pytest.raises(ValueError):
                project(panel, cells, markers)


def test_duplicate_marker_in_one_cell_rejected(tmp_path):
    with h5py.File(tmp_path/'panel.h5', 'w') as panel:
        write(panel, np.array([[3], [4]]))
        panel['indices'][1] = 0
        with pytest.raises(ValueError):
            project(panel, [0], [0])
