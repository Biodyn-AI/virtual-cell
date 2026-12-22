"""Synthetic arithmetic controls; no workbooks, source models or target values."""
import math
import unittest
import numpy as np
from vhcell.ram_benchmark import TREATMENTS,contrast_wells,fit_day1_gain,score_day


def wells():
    metadata=[];means=[];counts=[]
    for condition,treatment in enumerate(TREATMENTS):
        amplitudes=([1.,3.] if condition==0 else [2.,6.] if condition==1 else [condition+3.])
        for amplitude in amplitudes:
            index=len(metadata);metadata.append((1,index+1,treatment))
            curve=np.full(22,10.+index);curve[10:]+=amplitude*np.arange(1,13)
            means.append(curve);counts.append(np.full(22,1 if index%2==0 else 100))
    return np.array(means),np.array(counts),metadata


def cases():
    return {(name,clock):np.full((8,11),value) for name,clock,value in
        [('source',31,1.),('source',30,2.),('withdrawal',31,3.),('withdrawal',30,4.)]}


class WellArithmetic(unittest.TestCase):
    def test_baseline_equal_wells_and_clock_offsets(self):
        means,counts,metadata=wells();original=means.copy()
        for clock,start in [(30,1),(31,2)]:
            output=contrast_wells(means,counts,metadata,clock)
            self.assertEqual(output['replicate'],1)
            np.testing.assert_array_equal(output['well_counts'],[2,2,1,1,1,1,1,1,1])
            np.testing.assert_array_equal(output['media'],2*np.arange(start,start+11))
            np.testing.assert_array_equal(output['effects'][0],2*np.arange(start,start+11))
            # Counts1 versus100 must not turn equal well means into cell pooling.
            self.assertEqual(output['conditions'][1,0],4*start)
        np.testing.assert_array_equal(means,original)

    def test_available_cell_baseline_weights_frames_equally(self):
        means=np.zeros((9,22));means[1,:10]=np.arange(10);means[1,10:]=10
        counts=np.ones((9,22),dtype=int);counts[1,:10]=np.arange(1,11)
        metadata=[(2,i+1,t) for i,t in enumerate(TREATMENTS)]
        output=contrast_wells(means,counts,metadata,30)
        np.testing.assert_array_equal(output['effects'][0],np.full(11,5.5))
        self.assertEqual(output['replicate'],2)

    def test_zero_counts_invalid_values_shapes_and_metadata_fail(self):
        means,counts,metadata=wells()
        bad_counts=counts.copy();bad_counts[0,21]=0
        bad_means=means.copy();bad_means[0,0]=np.nan
        variants=[(means,bad_counts,metadata,30),(bad_means,counts,metadata,30),
            (means[:,:21],counts,metadata,30),(means,counts.astype(float),metadata,30),
            (means,counts,metadata,32),(means.astype(str),counts,metadata,30),
            (means,counts,[(3,*m[1:]) if i==0 else m for i,m in enumerate(metadata)],30),
            (means,counts,[(1,2,m[2]) if i==0 else m for i,m in enumerate(metadata)],30)]
        for arguments in variants:
            with self.subTest(clock=arguments[-1]),self.assertRaises(ValueError):contrast_wells(*arguments)
        with self.assertRaises(ValueError):contrast_wells(means[2:],counts[2:],metadata[2:],30)


class GainAndMetrics(unittest.TestCase):
    def test_single_signed_gain_uses_only_primary_clock31(self):
        native=cases();day1=-2*native['source',31]
        self.assertEqual(fit_day1_gain(native,day1,'source'),-2.)
        for key in native:
            if key!=('source',31):native[key][:]=991.
        self.assertEqual(fit_day1_gain(native,day1,'source'),-2.)
        self.assertEqual(fit_day1_gain(native,np.zeros((8,11)),'source'),0.)
        self.assertEqual(fit_day1_gain(native,3*cases()['source',31],'source'),3.)

    def test_exact_four_cases_and_both_baselines(self):
        native=cases();observed={30:np.full((8,11),-4.),31:np.full((8,11),-2.)}
        development={30:np.full((8,11),-3.),31:np.ones((8,11))}
        before={key:value.copy() for key,value in native.items()}
        report=score_day(-2,native,observed,development)
        self.assertEqual(report['model']['source'][30]['mae'],0.)
        self.assertEqual(report['model']['source'][31]['mae'],0.)
        self.assertEqual(report['model']['withdrawal'][30]['mae'],4.)
        self.assertEqual(report['model']['withdrawal'][31]['mae'],4.)
        self.assertEqual(report['model']['withdrawal'][31]['rmse'],4.)
        self.assertEqual([report['zero'][c]['mae'] for c in [30,31]],[4.,2.])
        self.assertEqual([report['day1_transfer'][c]['mae'] for c in [30,31]],[1.,3.])
        for key in native:np.testing.assert_array_equal(native[key],before[key])

    def test_mae_equal_doses_and_times_and_day_separation(self):
        native={key:np.zeros((8,11)) for key in cases()}
        observed={clock:np.zeros((8,11)) for clock in [30,31]};observed[31][0,0]=88
        report=score_day(1,native,observed,{clock:np.zeros((8,11)) for clock in [30,31]})
        self.assertEqual(report['zero'][31],{'mae':1.,'rmse':math.sqrt(88.),'dose_mae':[8.,0.,0.,0.,0.,0.,0.,0.]})
        self.assertEqual(report['zero'][30]['mae'],0.)
        second=score_day(1,native,{c:np.full((8,11),2.) for c in [30,31]},observed)
        self.assertEqual(second['zero'][31]['mae'],2.)
        self.assertEqual(report['zero'][31]['mae'],1.)

    def test_rmse_matches_independent_three_four_oracle(self):
        native={key:np.zeros((8,11)) for key in cases()}
        observed={c:np.zeros((8,11)) for c in [30,31]}
        observed[31][0,:2]=[3.,4.]
        report=score_day(1,native,observed,observed)
        self.assertEqual(report['zero'][31]['mae'],7/88)
        self.assertEqual(report['zero'][31]['rmse'],math.sqrt(25/88))
        self.assertEqual(report['model']['source'][31]['rmse'],math.sqrt(25/88))
        self.assertEqual(report['day1_transfer'][31]['rmse'],0.)
        huge={c:np.full((8,11),1e308) for c in [30,31]}
        with self.assertRaises(ValueError):score_day(0,native,huge,observed)

    def test_degenerate_nonfinite_and_invalid_contracts_fail(self):
        native=cases();zeros={key:np.zeros((8,11)) for key in native}
        with self.assertRaises(ValueError):fit_day1_gain(zeros,np.ones((8,11)),'source')
        for wrong in [np.ones((9,11)),np.full((8,11),np.inf),np.full((8,11),'1')]:
            with self.subTest(shape=wrong.shape),self.assertRaises(ValueError):fit_day1_gain(native,wrong,'source')
        for wrong in [{('source',31):np.ones((8,11))},{('source',32):np.ones((8,11)),**native}]:
            with self.assertRaises(ValueError):fit_day1_gain(wrong,np.ones((8,11)),'source')
        with self.assertRaises(ValueError):fit_day1_gain(native,np.ones((8,11)),'unknown')
        huge={key:np.full((8,11),1e308) for key in native}
        with self.assertRaises(ValueError):fit_day1_gain(huge,np.ones((8,11)),'source')
        for beta in [math.nan,math.inf,'1',True]:
            with self.subTest(beta=beta),self.assertRaises(ValueError):score_day(beta,native,{30:np.ones((8,11)),31:np.ones((8,11))},{30:np.ones((8,11)),31:np.ones((8,11))})
        with self.assertRaises(ValueError):score_day(1,native,{31:np.ones((8,11))},{30:np.ones((8,11)),31:np.ones((8,11))})


if __name__=='__main__':unittest.main()
