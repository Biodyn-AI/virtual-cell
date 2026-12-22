"""Scope and array controls; only the separate scalar toy uses a solver."""
from pathlib import Path
import sys
import sysconfig
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_ampk_energy as driver


class ScopeControls(unittest.TestCase):
    def valid(self):
        return {'schema':driver.SCHEMA,'status':'FROZEN_ROOT_REVIEWED','bounds':driver.BOUNDS,
            'solver':driver.SOLVER,'criteria':driver.CRITERIA,'run_directory':'runs/ampk_energy_v1',
            'private_prefix':str(driver.PRIVATE),'stdlib_root':sysconfig.get_path('stdlib'),
            'physical_units_assigned':False,'automatic_retries':0}

    def test_exact_scope_paths_library_and_limits(self):
        driver.require_plan(self.valid(),'a','a')
        for key,value in [('schema','old'),('status','DRAFT'),('run_directory','runs/other'),
                          ('private_prefix','/tmp/other'),('stdlib_root','/tmp/lib'),
                          ('solver',{}),('bounds',{}),('physical_units_assigned',True)]:
            with self.subTest(key=key):
                with self.assertRaises(ValueError):driver.require_plan(dict(self.valid(),**{key:value}),'a','a')
        with self.assertRaises(ValueError):driver.require_plan(self.valid(),'a','b')

    def test_known_native_hashes_are_predeclared(self):
        self.assertEqual(driver.ACCEPTED['runs/ampk_reference_v1/tight.npz'],
                         'bcba67382d76d459b35a5fe7bcaf802a9f9e756d0bbcbe195b4111ee20bf4cb9')
        self.assertEqual(len(driver.INPUTS),len(set(driver.INPUTS)))


class NumericalToyControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import numpy as np
            from scipy.integrate import solve_ivp
        except ImportError:raise unittest.SkipTest('Existing numerical libraries required; no install')
        cls.np=np;cls.solve=staticmethod(solve_ivp)

    def test_gross_scale_and_shape_nonfinite_rejection(self):
        n=self.np
        self.assertLess(driver.compare_arrays(n,n.array([.001]),n.array([.002]),n.array([2e6]),n.array([2e6])),1)
        with self.assertRaises(ValueError):driver.compare_arrays(n,n.ones((2,1)),n.ones(2))
        with self.assertRaises(ValueError):driver.compare_arrays(n,n.array([n.nan]),n.array([0.]))

    def test_synthetic_scalar_BDF_API_against_exp(self):
        # No human parameters or ENERGY8 RHS are evaluated here.
        result=self.solve(lambda t,y:-y,[0.,1.],[1.],t_eval=[0.,1.],**driver.SOLVER)
        self.assertTrue(result.success)
        self.assertLess(abs(float(result.y[0,-1])-float(self.np.exp(-1.))),1e-7)


if __name__=='__main__':unittest.main()
