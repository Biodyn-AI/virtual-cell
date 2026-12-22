"""Small checks against direct residual interpolation and a manual Gaussian solve."""
import unittest
import numpy as np
import torch
from scripts.repeat_viability_diagonal import TRANSPOSE,off,process,learn_kernel,net_inputs,neural,interpolate,base,alternatives,learn_ridge


class Surface(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng=np.random.default_rng(42)
        self.x=rng.uniform(40.,115.,(10,2,3))
        self.y=rng.uniform(30.,100.,(10,3,3))
        self.d=self.y.diagonal(axis1=1,axis2=2)
        self.site=np.repeat([0,1],5)
        self.pair=np.arange(10)//2

    def test_interpolation(self):
        v=np.tile([0.,30.,50.],(10,1))
        given=interpolate(v)
        np.testing.assert_array_equal(given['midpoint'][0],[15.,30.,15.,40.,30.,40.])
        np.testing.assert_array_equal(given['endpoint'][0],[15.,25.,15.,40.,25.,40.])
        baseline=base(self.x)
        pred=alternatives(self.x,baseline.diagonal(axis1=1,axis2=2),{'start':baseline},
                          np.zeros(3),np.zeros(2),learn_ridge(self.x,self.y))
        for key,p in pred.items():
            if key.startswith('start_'):
                np.testing.assert_allclose(p,off(baseline),rtol=0.,atol=1.e-12)
        self.assertEqual(len(pred),11)

    def test_manual_gp(self):
        w,var=process(self.x,np.zeros(3))
        x=self.x[0]
        def corr(i,j,k):
            r=np.sqrt(1.e-12+((i-k)**2+(j-k)**2)/1.5**2+
                      ((x[0,i]-x[0,k])**2+(x[1,j]-x[1,k])**2)/625.)
            return (1+r)*np.exp(-r)
        cov=np.array([[corr(i,i,j) for j in range(3)] for i in range(3)])
        link=np.array([corr(0,2,j) for j in range(3)])
        expected=link@np.linalg.inv(cov+.25*np.eye(3))
        np.testing.assert_allclose(expected,w[0,1],atol=1.e-12,rtol=0.)
        self.assertAlmostEqual(1.-expected@link,var[0,1])
        self.assertTrue((var>=0).all())
        reverse=process(self.x[:,::-1],np.zeros(3))[0]
        np.testing.assert_allclose(reverse[:,TRANSPOSE],w,atol=1.e-12,rtol=0.)
        rank=process(self.x,np.zeros(2))[0]
        np.testing.assert_allclose(rank[0],rank[5])

    def test_matched_controls(self):
        k=learn_kernel(self.x,self.y,self.pair,self.site,3)
        self.assertLessEqual(k['cost'],k['initial'])
        obs=(self.x,self.d,self.site)
        values=np.array(k['theta'])
        a=net_inputs(*obs,'net_blind',values)
        b=net_inputs(self.x,self.d*2,self.site,'net_blind',values)
        for u,v in zip(a,b,strict=True):torch.testing.assert_close(u,v,rtol=0.,atol=0.)
        start,features=net_inputs(*obs,'net_observed',values)
        self.assertEqual(features.shape,(2,10,6,27))
        self.assertTrue((features[...,22:]==0).all())
        np.testing.assert_allclose(start.numpy()*100.,off(base(self.x)),rtol=0.,atol=2.e-5)
        with self.assertRaises(ValueError):net_inputs(self.x,self.y,self.site,'net_surface',values)
        weights,estimate=neural(self.x,self.y,self.pair,self.site,*obs,'net_surface',values,steps=2,seeds=[3430])
        self.assertEqual(len(weights),1)
        self.assertTrue(np.isfinite(estimate).all())
        self.assertEqual(estimate.shape,(10,6))


if __name__=='__main__':unittest.main()
