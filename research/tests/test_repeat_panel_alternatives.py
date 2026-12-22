"""Standalone synthetic tests, including parity against study 353's own feature code."""
import inspect
import unittest
import numpy as np
from scipy.optimize import isotonic_regression
import scripts.repeat_panel_alternatives as alt

class AlternativeTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(42)

    def test_feature_parity(self):
        from scripts.repeat_panel_pooled_pit import features,WIDTHS,GRID
        np.testing.assert_array_equal(WIDTHS,alt.WIDTHS)
        np.testing.assert_array_equal(GRID[:-1],alt.GRID)
        x=self.rng.poisson(1,size=(128,20))
        q=self.rng.poisson(4,size=(768,20))
        x[:,2]=0
        q[:,2]=0
        ref=np.sort(self.rng.random((128,7,64)),axis=-1)
        full=np.sort(self.rng.random((768,7,64)).astype('f'),axis=-1)
        a,b=alt.features(x,q,ref,full)
        c,d=features(x,q,ref,full)
        np.testing.assert_allclose(a,c,rtol=0.,atol=2.e-14)
        np.testing.assert_allclose(b,d,rtol=0.,atol=2.e-14)
        aq,bq=alt.features(x,q[::-1],ref,full[::-1])
        np.testing.assert_allclose(a,aq,rtol=0.,atol=1.e-12)
        np.testing.assert_allclose(b,bq[::-1],rtol=0.,atol=1.e-12)

    def test_projection(self):
        values=self.rng.normal(.5,.4,size=(14,64))
        expected=np.stack([isotonic_regression(row,weights=alt.WIDTHS).x for row in values]).clip(0,1)
        np.testing.assert_allclose(alt.project(values.copy()),expected,atol=1.e-13,rtol=0.)

    def test_leaf_arithmetic(self):
        from sklearn.ensemble import RandomForestRegressor
        x=self.rng.normal(size=(90,8))
        query=self.rng.normal(size=(21,8))
        y=self.rng.poisson(4,size=90)
        forest=RandomForestRegressor(n_estimators=5,random_state=363,min_samples_leaf=8,max_features=1/3,n_jobs=1)
        forest.fit(x,np.log1p(y))
        truth=y[:,None]<=alt.GRID
        estimates=[]
        for tree in forest.estimators_:
            rows=tree.apply(x)
            estimates.append(np.stack([truth[rows==k].mean(axis=0) for k in tree.apply(query)]))
        q=alt.quantile_forest(x,y,query,seed=363,trees=5)
        np.testing.assert_allclose(q,np.mean(estimates,axis=0),atol=1.e-14,rtol=0.)

    def test_predictors(self):
        x=self.rng.normal(size=(192,74))
        q=self.rng.normal(size=(26,74))
        y=self.rng.integers(0,3,size=(len(x),7))*24
        y[:,0]=10000
        y[:,1]=0
        ref=np.sort(self.rng.random((len(x),7,64)),axis=-1)
        parent=np.sort(self.rng.random((len(q),7,64)).astype('f'),axis=-1)
        ref[:,2,:]=y[:,2,None]<=alt.GRID
        args=dict(trees=3,binary_rounds=3,rounds=3)
        p=alt.predict(x,y,ref,q,parent,**args)
        self.assertEqual(p.shape,(6,len(q),7,64))
        self.assertEqual(p.dtype,np.float32)
        self.assertTrue(np.all(np.diff(p,axis=-1)>=0))
        self.assertTrue(0<=p.min()<=p.max()<=1)
        np.testing.assert_array_equal(p[:4,:,0],0.)
        np.testing.assert_array_equal(p[:4,:,1],1.)
        np.testing.assert_array_equal(p[4,:,2],parent[:,2])
        np.testing.assert_array_equal(p[2,:,:,0],p[2,:,:,1])
        mix=len(x)/(len(x)+12000)
        np.testing.assert_allclose(p[5],mix*p[4]+(1-mix)*parent,atol=1.e-7,rtol=0.)
        reverse=alt.predict(x,y,ref,q[::-1],parent[::-1],**args)
        np.testing.assert_array_equal(reverse[:,::-1],p)
        self.assertEqual(list(inspect.signature(alt.predict).parameters)[:5],['x','y','held','q','parent'])
        with self.assertRaises(ValueError):
            alt.predict(x,y,ref[:-1],q,parent,**args)
        with self.assertRaises(ValueError):
            alt.predict(x,y,ref,q,np.full_like(parent,np.nan),**args)
        with self.assertRaises(ValueError):
            alt.predict(x,-y,ref,q,parent,**args)

    def test_reject_bad_counts(self):
        x=np.ones((128,20))
        q=np.ones((768,20))
        a=np.ones((128,7,64))
        b=np.ones((768,7,64))
        for bad in [q*-.1,q*.5,q*np.nan,q[:,1:]]:
            with self.assertRaises(ValueError):
                alt.features(x,bad,a,b)
        with self.assertRaises(ValueError):
            alt.features(x,q,a[:125],b)
