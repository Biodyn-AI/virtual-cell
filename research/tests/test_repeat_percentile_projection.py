"""Small exact permutation-orbit tests. All observations here are synthetic."""
from itertools import permutations
import unittest
import numpy as np
from scipy.stats import rankdata
from scripts.repeat_percentile_projection import project, bounds


class ProjectionTests(unittest.TestCase):
    def test_api(self):
        for bad in [np.empty((0,3)),np.empty((4,0)),np.zeros(2),np.zeros((2,2,2)),
                    [[0.,np.nan]],[[0.,np.inf]],[[1j]]]:
            with self.assertRaises(ValueError):
                project(bad)
        x=np.array([[-12,0,1,100]])
        before=x.copy()
        p=project(x)
        np.testing.assert_array_equal(x,before)
        np.testing.assert_array_equal(p,np.full(x.shape,.5))
        self.assertEqual(p.dtype,np.float64)
        self.assertFalse(np.shares_memory(x,p))

    def test_translation_outside_range_and_extreme_constants(self):
        x=np.array([[21.,-4.],[21.25,-3.75]])
        np.testing.assert_allclose(project(x),[[.375,.375],[.625,.625]],atol=1.e-14)
        huge=np.finfo(float).max
        with np.errstate(over='raise',invalid='raise'):
            p=project([[huge,huge],[huge,-huge]])
        np.testing.assert_array_equal(p,[[.5,.75],[.5,.25]])

    def test_column_and_row_equivariance(self):
        r=np.random.default_rng(301)
        x=r.normal(size=(13,4))
        x[7]=x[3]
        p=project(x)
        perm=r.permutation(len(x))
        np.testing.assert_allclose(project(x[perm,::-1]),p[perm,::-1],atol=1.e-13)
        np.testing.assert_allclose(project(p),p,atol=1.e-13)
        np.testing.assert_allclose(p[3],p[7],atol=1.e-13)

    def test_enumerate_small_orbits_and_tied_vertices(self):
        rng=np.random.default_rng(315)
        for n in range(1,7):
            v=(np.arange(n)+.5)/n
            vertices=np.array(list(permutations(v)))
            tied=(rankdata(np.arange(n)//2)-.5)/n
            tied_vertices=np.unique(np.array(list(permutations(tied))),axis=0)
            x=np.column_stack([rng.normal(size=(n,4)),np.arange(n)//2,
                               np.full(n,.8),v,tied,v+.27])
            p=project(x)
            lo,hi=bounds(x,p)
            np.testing.assert_allclose(p[:,-3:-1],x[:,-3:-1],atol=2.e-14)
            # Majorization certifies membership. The gradient inequality at all
            # vertices certifies Euclidean optimality without another solver.
            np.testing.assert_allclose(p.sum(0),n/2,atol=2.e-14)
            self.assertTrue(np.all(np.sort(p,axis=0).cumsum(0)>=v.cumsum()[:,None]-2.e-14))
            for j in range(x.shape[1]):
                d=x[:,j]-p[:,j]
                self.assertLessEqual(np.max((vertices-p[:,j])@d),2.e-13)
                def differences(truths):
                    return np.mean((truths-x[:,j])**2-(truths-p[:,j])**2,axis=1)
                improvement=differences(vertices)
                np.testing.assert_allclose([improvement.min(),improvement.max()],[lo[j],hi[j]],atol=2.e-13)
                tied_gain=differences(tied_vertices)
                self.assertTrue((tied_gain>=lo[j]-2.e-13).all() and (tied_gain<=hi[j]+2.e-13).all())
