import unittest
import numpy as np
from scripts.repeat_panel_shift_diagnostics import GRID, WIDTHS, roster, support, features, cross, observed


class Check(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42)
        self.x=rng.poisson(1.7,(896,20))
        self.y=rng.poisson(2.1,(128,7))
        self.p=np.sort(rng.random((128,7,64)),axis=-1)

    def test_grid(self):
        np.testing.assert_array_equal(GRID[:10],np.arange(10))
        self.assertEqual(len(WIDTHS),64)
        self.assertAlmostEqual(WIDTHS.sum(),np.log(2049))
        y=np.array([[0,1,2,3,4,2048,10000]])
        z=observed(y)
        np.testing.assert_array_equal(z.sum(-1),[[64,63,62,61,60,0,0]])

    def test_block_independence(self):
        for i in [0,4,7]:
            held=slice(16*i,16*i+16)
            y=self.y.copy()
            y[held]=999
            p=self.p.copy()
            p[:held.start]=.3
            p[held.stop:]=.125
            before=features(self.x,self.y,self.p,1)
            after=features(self.x,y,p,1)
            for x1,x2 in zip(before,after):
                np.testing.assert_array_equal(x1[held],x2[held])

    def test_support(self):
        q=np.array([[0.,2.]])
        x=np.column_stack([np.arange(12),np.full(12,2.)])
        y=np.arange(12)[:,None]
        mean,nearest,dist=support(q,x,y)
        np.testing.assert_allclose(mean[0,0],(np.arange(12)[:,None]<=GRID[:-1]).mean(0))
        np.testing.assert_allclose(nearest[0,0],(np.arange(8)[:,None]<=GRID[:-1]).mean(0))
        self.assertTrue(dist[0]>0)

    def test_cross(self):
        rng=np.random.default_rng(99)
        a,b,d=features(self.x,self.y,self.p,2)
        r=observed(self.y)[:,2]-self.p[:,2]
        g=cross(a,b,d,r)
        # Direct full cell × threshold × feature tensor for a small test.
        v=np.concatenate([a[:,None,:]*d[:,:,0,None],b[:,None,:]*d[:,:,1,None],d[:,:,2:],r[:,:,None]],axis=-1)
        self.assertEqual(v.shape[2],len(roster())+1)
        x=(v*np.sqrt(WIDTHS)[None,:,None]).reshape(-1,v.shape[2])
        np.testing.assert_allclose(g,x.T@x/len(r),atol=2e-13)
        w=rng.normal(size=len(g)-1)
        predicted=g[-1,-1]-2*g[-1,:-1]@w+w@g[:-1,:-1]@w
        np.testing.assert_allclose(predicted,(((r-v[:,:,:-1]@w)**2)@WIDTHS).mean())


if __name__=='__main__': unittest.main()
