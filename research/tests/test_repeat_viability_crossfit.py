"""Small fixtures for the 338 learner and its issuance boundary."""
import unittest
import numpy as np
from scripts.repeat_viability_crossfit import features,fit,corrections,objective,mass,MODES


class Learner(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = rng.uniform(-5.,108.,(18,2,3))
        self.base,self.a,self.b = rng.uniform(30.,110.,(3,18,3,3))
        self.flags = np.repeat([0.,1.],9)
        self.features = features(self.x,self.base,self.a,self.b,self.flags)

    def test_explicit_coordinates_and_order(self):
        x = np.array([[[100.,99.,98.],[105.,100.,99.]]])
        base = np.full((1,3,3),98.)
        phi = features(x,base,base+8.,base,np.array([1.]))
        expected = [1.,.46,.55,(x.mean()-75)/50,-1.,.4,.1,.07,0.,.25,.8,0.,1.,0.,
                    -.35,-.1,-.46,-.55,.46*.55,.46*.4,-.4]
        np.testing.assert_allclose(phi[0,0,0],expected+expected,rtol=0.,atol=2.e-15)
        reverse = features(self.x[:,::-1],*(r.transpose(0,2,1) for r in [self.base,self.a,self.b]),self.flags)
        np.testing.assert_allclose(reverse.swapaxes(1,2),self.features,atol=2.e-15,rtol=0.)

    def test_mass_gradient_and_ablations(self):
        pairs = np.repeat([1,2,3],[1,3,14])
        weights = mass(pairs)
        np.testing.assert_allclose([weights[pairs==k].sum() for k in (1,2,3)],1/3.)
        z = self.features.reshape(-1,42)
        y = (self.base-80.).ravel()
        w = np.linspace(-1.,1.,42)
        unit = np.eye(42)
        obj = lambda value:objective(value,z,y,weights.ravel())[0]
        numerical = [(obj(w+v*1.e-5)-obj(w-v*1.e-5))/(2.e-5) for v in unit]
        np.testing.assert_allclose(objective(w,z,y,weights.ravel())[1],numerical,atol=2.e-9,rtol=0.)
        coef,report = fit(self.features,self.base-80.,pairs,self.flags)
        self.assertEqual(len(report),5)
        self.assertEqual(coef.shape,(5,42))
        np.testing.assert_array_equal(coef[0,6:21],0.)
        np.testing.assert_array_equal(coef[1,21:],0.)
        np.testing.assert_array_equal(coef[2,[5,19,20,26,40,41]],0.)
        self.assertGreater(np.abs(coef[3]-coef[4]).max(),1.e-6)
        for k in MODES:
            self.assertLess(report[k]['gradient'],1.e-7)

    def test_bounded_corrections_and_no_extra_inputs(self):
        bank = dict(boost_raw=self.a,pooled_median=self.b,joint_no_indicator=self.b,full_order=self.a)
        estimates = corrections(self.x,bank,np.zeros((5,42)))
        self.assertEqual(list(estimates),['local_only',*MODES])
        for method in MODES:
            np.testing.assert_allclose(estimates[method],estimates['local_only'])
        with self.assertRaises(ValueError):
            corrections(self.x,dict(bank,center=self.x[:,0,0]),np.zeros((5,42)))


if __name__=='__main__':unittest.main()
