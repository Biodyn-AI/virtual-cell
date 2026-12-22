from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_fitness_assay import center_mix_weight, transport, ridge_rna


def test_tissue_transfer_uses_a_source_assay_intercept_and_weighted_deviations():
    anchor=np.array([[10.,20.]])
    zero=np.array([[1.,2.]])
    one=np.array([[3.,4.]])
    got=transport(anchor,zero,one,np.array([.25,.75]))
    np.testing.assert_allclose(got,[[11.5,23.5]])


def test_centered_weight_is_one_for_perfect_organoid_deviation_and_invariant_to_offsets():
    a=np.array([[1.,3.],[-1.,2.],[2.,-1.]])
    b=np.array([[3.,2.],[-3.,-5.],[1.,3.]])
    w=center_mix_weight(a+60,b+70,b-2)
    assert np.all(w>.99) and np.all(w<=1)


def test_ridge_matches_naive_linear_solution_after_source_scaling():
    x=np.array([[0.,2.,1.],[2.,0.,1.],[1.,1.,1.]])
    q=np.array([[.5,1.5,1.]])
    y=np.array([[2.,0.],[4.,1.],[3.,1.]])
    a=(x-x.mean(0))/np.maximum(x.std(0),.1)
    b=(q-x.mean(0))/np.maximum(x.std(0),.1)
    expected=y.mean(0)+b@np.linalg.solve(a.T@a+3*.5*np.eye(3),a.T@(y-y.mean(0)))
    np.testing.assert_allclose(ridge_rna(x,y,q,[.5])[.5],expected)
