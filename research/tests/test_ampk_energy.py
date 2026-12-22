"""Synthetic unit-rate fixtures only; no human-profile solve."""
import math
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from vhcell.ampk_energy import fluxes,rhs,project,BINDING,METABOLISM


class EnergyKernel(unittest.TestCase):
    def parameters(self):
        binding={k:1. for k in BINDING};metabolism={k:1. for k in METABOLISM}
        metabolism.update(n=2.,TCr=10.)
        return binding,metabolism

    def test_manual_unit_rate_values_and_source_CK_orientation(self):
        b,m=self.parameters();net,pos,neg=fluxes([1.,2.,3.,4.,5.,6.,7.,8.],b,m)
        expected=[-1.,3.,7.,2.,3.,-1./16.,.8,10./36.]
        for actual,wanted in zip(net,expected):self.assertAlmostEqual(actual,wanted)
        self.assertEqual(pos[:3],[5.,10.,15.]);self.assertEqual(neg[:3],[6.,7.,8.])
        self.assertEqual((pos[5],neg[5]),(3./16.,4./16.))
        self.assertEqual((pos[7],neg[7]),(18./36.,8./36.))

    def test_two_inventories_annihilate_rhs(self):
        b,m=self.parameters()
        for y in [[1.,2.,3.,4.,5.,6.,7.,8.],[0.,1.,0.,0.,1.,0.,0.,0.]]:
            d=rhs(0.,y,b,m)
            self.assertAlmostEqual(d[0]+d[1]+d[2]+d[5]+d[6]+d[7],0.)
            self.assertAlmostEqual(d[4]+d[5]+d[6]+d[7],0.)

    def test_exact_native_projection_and_calcium_reset_identity(self):
        native=list(map(float,range(1,20)))
        self.assertEqual(project(native),[1.,2.,3.,4.,21.,27.,29.,31.])
        native[4]=.25
        self.assertEqual(project(native),[1.,2.,3.,4.,21.,27.,29.,31.])
        with self.assertRaises(ValueError):project([0.]*18)

    def test_CK_barrier_signs_and_zero_ADP_real_domain(self):
        b,m=self.parameters()
        self.assertGreater(rhs(0.,[1.,2.,3.,0.,5.,6.,7.,8.],b,m)[3],0.)
        self.assertLess(rhs(0.,[1.,2.,3.,10.,5.,6.,7.,8.],b,m)[3],0.)
        self.assertEqual(fluxes([1.,0.,3.,4.,5.,6.,7.,8.],b,m)[0][6],0.)

    def test_no_clipping_or_nonfinite_extension(self):
        b,m=self.parameters()
        for adp in [-1e-30,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):fluxes([1.,adp,3.,4.,5.,6.,7.,8.],b,m)
        altered=dict(m,kmd=0.)
        with self.assertRaises(ValueError):fluxes([1.]*8,b,altered)


if __name__=='__main__':unittest.main()
