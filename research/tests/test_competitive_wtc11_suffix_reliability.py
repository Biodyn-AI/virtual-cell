import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_library_matching_removes_query_gene_and_jackknifes_both_candidate_axes():
    from competitive_wtc11_suffix_reliability import directional, contrast
    x = np.array([[50., 0, 3, 1], [2, 30., 0, 5], [4, 5, 20., 0]])
    y = np.array([[12., 1, 2, 1], [1, -20., 0, 4], [3, 5, -8., 0]])
    targets, genes = ['A', 'B', 'C'], ['A', 'B', 'C', 'D']
    m, err = directional(x, y, targets, genes)
    for i in range(3):
        g = np.arange(4) != i
        np.testing.assert_allclose(err[i], np.abs(x[i,g] - y[i,g]).mean())
        for j in range(3):
            np.testing.assert_allclose(m[i,j], np.corrcoef(x[i,g],y[j,g])[0,1])
    def gap(a):
        return np.diag(a).mean() - a[~np.eye(len(a),dtype=bool)].mean()
    omit = [gap(m[np.ix_(np.arange(3)!=i,np.arange(3)!=i)]) for i in range(3)]
    measured = contrast(m)
    np.testing.assert_allclose(measured['advantage'],gap(m))
    np.testing.assert_allclose(measured['jackknife_se'],np.std(omit)*np.sqrt(2))
