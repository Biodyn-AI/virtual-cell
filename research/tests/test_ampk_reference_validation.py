"""Manufactured numeric records only; no AMPK source or solver is called."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from vhcell.ampk_reference_validation import validate_reference

STATES = ['AMP','ADP','ATP','PCr','Ca','CaM','CaCaM','CaMKK','CaMKK_act',
          'AMPK','pAMPK','AMP_AMPK','ADP_AMPK','ATP_AMPK','AMP_pAMPK',
          'ADP_pAMPK','ATP_pAMPK','AMPKAR','pAMPKAR']
FLUXES = [f'J{i}' for i in range(1,22)] + ['JCa','JCaMKK_act',
          'JCaMKK_dephos','Jgly','Jhydro','JAK','Joxphos','JCK']


def fixture():
    initials = dict(zip(STATES, [1,0,3,4,.1,1,0,1,0,1,0,0,0,0,0,0,0,1,0]))
    bound = STATES[11:17]
    pools = {'AXP':dict.fromkeys(['AMP','ADP','ATP']+bound,1),
             'AMPK':dict.fromkeys(['AMPK','pAMPK']+bound,1),
             'reporter':{'AMPKAR':1,'pAMPKAR':1},
             'CaM':{'CaM':1,'CaCaM':1}, 'CaMKK':{'CaMKK':1,'CaMKK_act':1},
             'formal_Ca':{'Ca':1,'CaCaM':1}}
    derivative = {s:{} for s in STATES}
    for s, c in [('AMP',-1),('AMPK',-1),('AMP_AMPK',1)]: derivative[s]['J1']=c
    for s, c in [('Ca',-1),('CaM',-1),('CaCaM',1)]: derivative[s]['JCa']=c
    times = [0,.001,.01,.1,.5,1,2,5]+list(range(10,601,10))
    profile = {'state_order':STATES[:], 'flux_order':FLUXES[:], 'pools':pools,
               'initials':initials, 'TCr':39., 'stress_times':times,
               'calcium_state_index':4, 'calcium_reset_singleton':[.25],
               'derivative_coefficients':derivative}
    basal = list(initials.values())
    stress = [[(.25 if i==4 else v)]*68 for i,v in enumerate(basal)]
    record = {'basal':basal, 'stress':stress, 'basal_rhs':[0.]*19,
              'stress_rhs':[[0.]*68 for _ in STATES],
              'basal_flux':{k:[0.]*29 for k in ['signed','positive','negative']},
              'stress_flux':{k:[[0.]*68 for _ in FLUXES] for k in ['signed','positive','negative']}}
    return profile, record, copy.deepcopy(record)


def flux(record, positive, negative):
    signed = positive-negative
    for k,v in [('signed',signed),('positive',positive),('negative',negative)]:
        record['basal_flux'][k][0]=v;record['stress_flux'][k][0]=[v]*68
    for i,c in [(0,-1),(9,-1),(11,1)]:
        record['basal_rhs'][i]=c*signed;record['stress_rhs'][i]=[c*signed]*68


class ReferenceValidation(unittest.TestCase):
    def test_valid_records_report_all_pools_and_do_not_mutate(self):
        profile, a, b = fixture(); before=copy.deepcopy((profile,a,b))
        result=validate_reference(profile,a,b)
        self.assertTrue(result['passed'])
        self.assertEqual(set(result['standard']['pools']),set(profile['pools']))
        self.assertEqual(result['standard']['pools']['formal_Ca']['reset_jump'],.15)
        self.assertEqual((profile,a,b),before)

    def test_wrong_matrix_orientation_rejected(self):
        p,a,b=fixture();a['stress']=[list(v) for v in zip(*a['stress'])]
        with self.assertRaisesRegex(ValueError,'stress'):validate_reference(p,a,b)

    def test_nonfinite_states_rhs_and_flux_rejected(self):
        for target in ['state','rhs','flux']:
            p,a,b=fixture()
            if target=='state':a['stress'][0][10]=float('nan')
            elif target=='rhs':a['basal_rhs'][1]=float('inf')
            else:a['stress_flux']['negative'][2][4]=float('nan')
            with self.subTest(target=target),self.assertRaises(ValueError):validate_reference(p,a,b)

    def test_tiny_negative_ADP_is_outside_real_fractional_power_domain(self):
        p,a,b=fixture();a['basal'][1]=-1e-12;a['stress'][1]=[-1e-12]*68
        r=validate_reference(p,a,b)
        self.assertFalse(r['passed']);self.assertFalse(r['standard']['ADP_nonnegative'])
        self.assertTrue(r['standard']['state_floor_passed'])

    def test_small_negative_other_state_is_reported_without_clipping(self):
        p,a,b=fixture()
        for record in [a,b]: record['basal'][10]=-1e-12;record['stress'][10]=[-1e-12]*68
        r=validate_reference(p,a,b)
        self.assertTrue(r['passed']);self.assertEqual(r['standard']['state_minimum'],-1e-12)
        self.assertFalse(r['standard']['exact_nonnegative_state_domain'])

    def test_PCr_upper_boundary_is_enforced(self):
        p,a,b=fixture();a['basal'][3]=40.;a['stress'][3]=[40.]*68
        r=validate_reference(p,a,b)
        self.assertFalse(r['passed']);self.assertFalse(r['standard']['PCr_domain_passed'])

    def test_state_below_floor_fails(self):
        p,a,b=fixture();a['basal'][10]=-1e-8;a['stress'][10]=[-1e-8]*68
        self.assertFalse(validate_reference(p,a,b)['standard']['state_floor_passed'])

    def test_pool_drift_is_checked_against_segment_origin(self):
        p,a,b=fixture();a['basal'][5]+=.01;a['stress'][5]=[1.01]*68
        r=validate_reference(p,a,b)
        self.assertFalse(r['passed']);self.assertGreater(r['standard']['pools']['CaM']['basal_scaled_drift'],1)

    def test_calcium_only_reset_has_exact_copy_contract(self):
        p,a,b=fixture();a['stress'][2][0]+=1e-12
        r=validate_reference(p,a,b)
        self.assertFalse(r['passed']);self.assertFalse(r['standard']['reset_copy_equal'])

    def test_stress_pool_drift_after_correct_reset_fails(self):
        p,a,b=fixture();a['stress'][6][-1]=.01
        r=validate_reference(p,a,b)
        self.assertFalse(r['passed']);self.assertGreater(r['standard']['pools']['formal_Ca']['stress_scaled_drift'],1)

    def test_cancellation_aware_flux_convergence_uses_gross_activity(self):
        p,a,b=fixture();flux(a,1e6+.1,1e6);flux(b,1e6+.11,1e6)
        r=validate_reference(p,a,b)
        self.assertTrue(r['passed']);self.assertLess(r['convergence']['flux_stress_max_scaled'],1)
        self.assertGreater(r['convergence']['flux_max_abs_difference'],.009)

    def test_gross_activity_uses_absolute_raw_directional_terms(self):
        p,a,b=fixture();flux(a,-1e6,-1e6+1);flux(b,-1e6+5,-1e6+1)
        r=validate_reference(p,a,b)
        self.assertTrue(r['passed']);self.assertEqual(r['standard']['positive_activity_minimum'],-1e6)
        self.assertFalse(r['standard']['directional_activities_nonnegative'])

    def test_signed_net_identity_and_RHS_identity_are_independent(self):
        p,a,b=fixture();a['basal_flux']['signed'][0]=1.
        self.assertGreater(validate_reference(p,a,b)['standard']['net_identity_max_scaled'],1)
        p,a,b=fixture();a['stress_rhs'][0][-1]=1.
        self.assertGreater(validate_reference(p,a,b)['standard']['RHS_identity_max_scaled'],1)

    def test_state_and_flux_convergence_can_each_fail(self):
        p,a,b=fixture();b['stress'][3][-1]+=.01
        self.assertGreater(validate_reference(p,a,b)['convergence']['state_stress_max_scaled'],1)
        p,a,b=fixture();flux(b,1.,0.)
        self.assertGreater(validate_reference(p,a,b)['convergence']['flux_stress_max_scaled'],1)

    def test_profile_order_and_nonconserved_pool_fail_closed(self):
        p,a,b=fixture();p['initials']=dict(reversed(list(p['initials'].items())))
        with self.assertRaises(ValueError):validate_reference(p,a,b)
        p,a,b=fixture();p['pools']['formal_Ca']['CaCaM']=3
        with self.assertRaises(ValueError):validate_reference(p,a,b)


if __name__=='__main__':unittest.main()
