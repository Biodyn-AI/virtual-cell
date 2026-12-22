import unittest
import numpy as np
from scripts.repeat_panel_opportunity import recover, optimise, minimax, out_of_lab, objective


class Check(unittest.TestCase):
    def setUp(self):
        # Distinct known minimizers at different sites, plus a redundant column.
        self.true = np.array([.15, .35, .65, .85])
        self.grams = np.array([[[1. + (x-t)*(y-t) for x in (0,1,.5)]
                               for y in (0,1,.5)] for t in self.true])

    def test_gram(self):
        residuals = np.random.default_rng(42).normal(size=(3,8,7))
        names=['q','r','s']
        score=lambda x: (x*x).mean(0)
        points = {k:score(x) for k,x in zip(names,residuals)}
        for i,k in enumerate(names):
            for j in range(i+1,3):
                for w,prefix in [(.5,''),(.25,'25:'),(.75,'75:')]:
                    points[prefix+k+'+'+names[j]]=score(w*residuals[i]+(1-w)*residuals[j])
        g, e, mineig = recover(points,names)
        self.assertLess(e,1e-12)
        self.assertGreater(mineig,-1e-12)
        np.testing.assert_allclose(g,np.einsum('icm,jcm->mij',residuals,residuals)/8)
        points['75:q+r'][0]+=.001
        with self.assertRaises(ValueError): recover(points,names)

    def test_single(self):
        w,gap = optimise(self.grams)
        self.assertTrue(np.all(w>=0))
        np.testing.assert_allclose(w.sum(1),1)
        np.testing.assert_allclose(w@[0,1,.5],self.true,atol=2e-6)
        self.assertLess(gap,1e-9)

    def test_boundary(self):
        w,gap=optimise(np.array([[[2.,2.5],[2.5,4.]]]))
        np.testing.assert_allclose(w,[[1.,0.]],atol=1e-10)
        self.assertLess(gap,1e-9)

    def test_outer(self):
        stack=self.grams[:,None]
        w,gap=out_of_lab(stack,0)
        np.testing.assert_allclose(w@[0,1,.5],self.true[1:].mean(),atol=1e-7)
        stack[0]=np.nan
        np.testing.assert_array_equal(w,out_of_lab(stack,0)[0])

    def test_minimax(self):
        g=np.repeat(self.grams[:,None],2,axis=1)
        w,dual,lower,upper=minimax(g,np.ones(4))
        np.testing.assert_allclose(w@[0,1,.5],.5,atol=3e-6)
        self.assertTrue(np.all(dual>=0))
        self.assertAlmostEqual(float(dual.sum()),1.)
        self.assertLessEqual(lower,1.1225+1e-11)
        self.assertGreaterEqual(upper,1.1225-1e-11)
        self.assertLess(upper-lower,1e-8)
        self.assertAlmostEqual(max(objective(g,w)),upper,places=10)


if __name__=='__main__': unittest.main()
