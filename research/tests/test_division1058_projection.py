from scripts.division1058_projection import geometry
import numpy as np


def test_reversed_duplicates_and_edges_beyond_the_window():
    rows = [(1,3,1,1,1,1),(0,7,1,1,1,1),(2,9,1,1,1,1)]
    values,arcs = geometry(rows,[(7,3),(3,7),(9,3),(7,9),(3,4),(9,4)])
    np.testing.assert_equal(values[:,1],[7,3,9])
    np.testing.assert_equal(arcs,[[0,1],[1,2]])
