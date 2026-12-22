import unittest
import numpy as np
from scipy.optimize import isotonic_regression
from scripts.repeat_panel_shift_diagnostics import GRID, state, prepare,roster,features,cross,WIDTHS
from scripts.repeat_panel_matched import equations,solve,learn,correction,forecast,query_state,METHODS


class Fixed(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(128)
        self.x=rng.poisson(3.,(896,20))
        self.y=rng.poisson(2.,(128,7))
        self.p=np.sort(rng.random((128,7,64)),axis=-1)
        self.q=np.sort(rng.random((768,7,64)),axis=-1)
        self.w=rng.normal(scale=.02,size=(6,7,len(roster())))

    def test_feature_locality(self):
        for i in [0,5,7]:
            ix=slice(i*16,i*16+16)
            y=self.y.copy()
            y[ix]=99
            p=self.p.copy()
            p[:ix.start]=.9
            p[ix.stop:]=.1
            old=features(self.x,self.y,self.p,1)
            new=features(self.x,y,p,1)
            for x1,x2 in zip(old,new):
                np.testing.assert_array_equal(x1[ix],x2[ix])
            np.testing.assert_array_equal(query_state(self.p[ix]),state(self.p)[ix])

    def test_equations(self):
        g=equations(self.x,self.y,self.p)
        rng=np.random.default_rng(19)
        delta=rng.normal(size=len(roster()))
        # Direct marker loss in the archived scoring measure.
        y=(self.y[:,1,None]<=GRID[:-1])-self.p[:,1]
        a,b,d=features(self.x,self.y,self.p,1)
        design=np.concatenate((d[:,:,0,None]*a[:,None,:],d[:,:,1,None]*b[:,None,:],d[:,:,2:]),axis=2)
        r=y-design@delta
        np.testing.assert_allclose(np.r_[delta,-1.]@g[1]@np.r_[delta,-1.],((r*r)@WIDTHS).mean())
        weights=learn(np.stack([g,g]),4096)
        np.testing.assert_array_equal(weights[0],weights[-1])
        np.testing.assert_allclose(weights[-2],weights[-1]*2.)
        for k,family in enumerate(['reference','state','visible'],1):
            idx=[i for i,(category,name) in enumerate(roster()) if category==family]
            self.assertTrue(np.all(weights[k][:,idx]==0.))
        counts=[i for i,(category,name) in enumerate(roster()) if category=='bands']
        self.assertTrue(np.all(weights[:,:,counts]==0.))
        raw=solve(g,exclude=None)
        np.testing.assert_array_equal(weights[4],raw)

    def test_prediction_projection(self):
        adj=correction(self.x,self.y,self.q,self.w)
        self.assertEqual(adj.shape,(6,768,7,64))
        a,b,d=features(self.x,self.y,self.q,1,prepare(self.x,self.y,False),query_state(self.q))
        k=9
        row=np.column_stack([d[k,:,0,None]*a[k],d[k,:,1,None]*b[k],d[k,:,2:]])
        np.testing.assert_allclose(row@self.w[0,1],adj[0,k,1],atol=1e-14)
        out=forecast(self.x,self.y,self.q,self.w)
        self.assertEqual(out.shape,adj.shape)
        self.assertGreaterEqual(out.min(),0.)
        self.assertLessEqual(out.max(),1.)
        self.assertGreaterEqual(np.diff(out,axis=-1).min(),0.)
        direct=isotonic_regression(self.q[k,1]+adj[0,k,1],weights=WIDTHS).x.clip(0,1)
        np.testing.assert_allclose(out[0,k,1],direct,rtol=0,atol=2e-12)

    def test_reverse(self):
        x=np.vstack((self.x[:128],self.x[128:][::-1]))
        normal=correction(self.x,self.y,self.q,self.w)
        backward=correction(x,self.y,self.q[::-1],self.w)
        np.testing.assert_allclose(normal,backward[:,::-1],rtol=0,atol=2e-12)

    def test_names(self):
        self.assertEqual(list(METHODS),['matched_proxy387','matched_no_reference387','matched_no_state387',
                                        'matched_no_visible387','matched_unshrunk387','matched387'])


if __name__=='__main__': unittest.main()
