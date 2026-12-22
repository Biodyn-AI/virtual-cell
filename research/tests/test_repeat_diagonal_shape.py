import unittest
import numpy as np
from scripts.repeat_diagonal_shape import encode, clip, folds, choose, scoring, training_mask, infer, forecast

class Shape(unittest.TestCase):
    def setUp(self):
        self.x=np.array([[110.,105.,95.,90.],[100.,100.,100.,100.],[60.,45.,15.,0.]])
    def test_features(self):
        z,c,s=encode('shape',self.x)
        np.testing.assert_allclose(c,[100.,100.,30.])
        np.testing.assert_array_equal(s,[20.,20.,60.])
        np.testing.assert_allclose(z[:,:4],[[.5,.25,-.25,-.5],[0.,0.,0.,0.],[.5,.25,-.25,-.5]])
        np.testing.assert_array_equal(z[:,4:],[[0.,0.,1.],[0.,1.,0.],[1.,0.,0.]])
        for mode,cols in [('shape',7),('noflags',4),('raw',4),('unscaled',7),('midpoint_shape',7),('location',9)]:
            z,c,s=encode(mode,self.x)
            self.assertEqual(z.shape,(3,cols))
            if mode in ('raw','unscaled'): np.testing.assert_array_equal(s,np.ones(3))
    def test_shift_scale_invariance(self):
        z,c,s=encode('noflags',self.x)
        u,a,b=encode('noflags',3*self.x+17.)
        np.testing.assert_allclose(z,u,atol=1.e-12)
        np.testing.assert_allclose(a,3*c+17.)
        np.testing.assert_allclose(b[[0,2]],3*s[[0,2]])
    def test_screen_limits(self):
        z=np.ones((25,4))
        z[0,0]=100.
        self.assertEqual(infer(z),(False,True))
        self.assertEqual(infer(self.x),(True,False))
        self.assertEqual(infer(np.vstack([z,np.ones(4)])),(False,False))
        np.testing.assert_array_equal(clip(np.array([-3.,104.]),infer(self.x)),[0.,104.])
    def test_pairs_plates(self):
        pair=np.array(list('aabbccdeFFGGHHIJ'))
        site=np.repeat(['S','H'],8)
        f=folds(site,pair)
        self.assertTrue(all(len(set(f[pair==p]))==1 for p in set(pair)))
        rev=folds(site[::-1],pair[::-1])
        np.testing.assert_array_equal(f,rev[::-1])
        q=np.array([True,False,False,True,False])
        mask=training_mask(q,np.array(['A','A','B','','']))
        np.testing.assert_array_equal(mask,[False,False,True,False,True])
    def test_pair_site_balanced(self):
        z=scoring(np.array([2.,4.,5.,12.]),np.array(['a','a','b','c']),np.array(['S','S','S','H']))
        self.assertEqual(z,{'S':4.,'H':12.,'balanced':8.})
        metric={name:{'balanced':1.} for name in ('shape_tabdpt_mean','shape_tabdpt_median','shape_tabicl_mean','shape_tabicl_median')}
        self.assertEqual(choose(metric),'shape_tabicl_median')
        metric['shape_tabdpt_mean']['balanced']=0.5
        self.assertEqual(choose(metric),'shape_tabdpt_mean')
    def test_fixed_model(self):
        def dummy(engine,x,y,q,n):
            self.assertEqual(n,4)
            np.testing.assert_allclose(y,[1.,1.,1.])
            return np.ones((2,len(q)))
        f=forecast(self.x,np.array([120.,120.,90.]),self.x,['shape'],dummy)
        self.assertEqual(len(f),4)
        for val in f.values():np.testing.assert_allclose(val,[120.,120.,90.])

if __name__=='__main__':unittest.main()
