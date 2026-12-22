"""Synthetic invariance and ablation checks. No archived rows needed."""
import unittest
import numpy as np
from scripts.repeat_citrate_within import pool, designs, predict, classify, CONTROLS

class ModelTests(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(349)
        self.x = np.column_stack((r.dirichlet(np.ones(4),11),r.dirichlet(np.ones(5),11),
                                  r.uniform(.4,.99,11)))
        self.d = np.repeat(np.arange(5),[1,2,2,3,3])
        self.y = r.dirichlet(np.ones(6),11)

    def test_exact_low_mass_and_zero(self):
        v=np.array([[.001,0.],[0.,.1],[0.,0.],[.2,.1]])
        d=np.array([0,0,0,1])
        q=pool(v,d)
        donor=np.array([1.,100.])/101
        prior=.5*(.101/3)/(1+16*(1-np.sqrt(donor[0])))
        expected=.001*(v[0]+prior*donor)/(.001+prior)
        np.testing.assert_allclose(q[0],expected,atol=1.e-15)
        np.testing.assert_array_equal(q[2:],v[2:])
        np.testing.assert_allclose(q.sum(1),v.sum(1),atol=1.e-15)
        np.testing.assert_allclose(pool(v,d,'constant')[0],(2*v[0]+.001*donor)/3)
        self.assertGreater(pool(v,d,'mass')[0,1],q[0,1])
        self.assertLess(pool(v,d,'distance')[0,1],q[0,1])

    def test_unrelated_and_repeats(self):
        x,d=self.x,self.d
        v=x[:,1:4].copy()
        a=pool(v,d)
        v[d==1]*=.2
        np.testing.assert_array_equal(a[d!=1],pool(v,d)[d!=1])
        repeated=np.repeat(np.arange(len(x)),np.where(d==3,3,1))[::-1]
        np.testing.assert_allclose(pool(v[repeated],d[repeated]),pool(v,d)[repeated],atol=1.e-14)
        with self.assertRaises(ValueError):pool(-v,d)

    def test_spectra(self):
        x,d,y=self.x,self.d,self.y
        held=d==3
        all_terms=designs(x,d)
        self.assertEqual(len(CONTROLS),7)
        self.assertEqual(len(all_terms),9)
        np.testing.assert_array_equal(all_terms['within_original_templates'][1],all_terms['closure_double'][1])
        np.testing.assert_array_equal(all_terms['within_lactate'][1],all_terms['closure_double'][1])
        self.assertEqual(all_terms['within_no_templates'][1].shape,(11,0,6))
        for terms in all_terms.values():
            q,check=predict(terms,y,1-x[:,9],d,held)
            np.testing.assert_allclose(q.sum(1),1.,atol=2.e-14)
            self.assertTrue(np.all(q>=0))
            changed=y.copy()
            changed[held]=np.nan
            q2,_=predict(terms,changed,1-x[:,9],d,held)
            np.testing.assert_array_equal(q,q2)
            self.assertLess(check['stationarity'],1.e-9)
        held[6]=False
        with self.assertRaises(ValueError):predict(all_terms['within'],y,1-x[:,9],d,held)

    def test_low(self):
        x=self.x
        a,b=1-x[:,0],1-x[:,4]
        z=np.minimum(a/np.median(a),b/np.median(b))
        np.testing.assert_array_equal(classify(x),z<np.median(z))

    def test_order_and_donor_replication(self):
        x,d,y=self.x,self.d,self.y
        select=np.repeat(np.arange(len(d)),np.where(d==3,2,1))[::-1]
        p=lambda rows:predict(designs(x[rows],d[rows])['within'],y[rows],1-x[rows,9],d[rows],d[rows]==2)[0]
        np.testing.assert_allclose(p(select)[::-1],p(np.arange(len(d))),atol=2.e-11,rtol=0.)
