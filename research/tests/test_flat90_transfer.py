"""Checks that missing endpoints and identity conflicts cannot become apparent wins."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from score_flat90_transfer import folds_by_time, score_subset, registered_forecast, historical_symbols


class FlatTransfer(unittest.TestCase):
    def test_primary_uses_only_its_required_means(self):
        self.assertEqual(folds_by_time([2, 2, 4, 4, 0, 0], [1]*6, [0,0,9,9,12,12]), [0,1,None])
        self.assertEqual(folds_by_time([0, 4], [1,1], [0,9]), [None,None])

    def test_endpoints_and_complete_curves_use_different_eligibility(self):
        observed = {'A':[0.,1.,None], 'B':[0.,0.,1.], 'CDH1':[0.,2.,2.]}
        models = {'arm':{g:{'rna_fold':[1.,2.,4.]} for g in observed}}
        first = score_subset(models,observed,['A','B'],[1])
        full = score_subset(models,observed,['A','B'],[1,2])
        self.assertEqual(first['genes'], ['A','B'])
        self.assertEqual(full['genes'], ['B'])
        self.assertEqual(first['mae']['persistence'],first['mae']['no_change'])
        self.assertAlmostEqual(full['mae']['persistence'],.5)

    def test_previous_symbol_must_be_unique_and_unoccupied(self):
        rows = [dict(symbol='X',prev_symbol='OLD|Y|AMB'),dict(symbol='Y',prev_symbol='AMB')]
        self.assertEqual(historical_symbols(rows,{'X','Y'}), {'X':['X','OLD'], 'Y':['Y']})

    def test_joint_freeze_rejects_an_incomplete_arm(self):
        spec = {'minutes':[0,540],'deprivation_hours':48,'bolus_nM':3.12,'reference':'own_0h'}
        doc = dict(series='X',rna_minutes=[0,540],deprivation_hours=48,bolus_nM=3.12,reference='own T0',
                   models={'mixed_cycle_parent':{},'flat90_shrunk':{},'flat90_full':{}})
        with self.assertRaises(ValueError):
            registered_forecast(doc,'X',spec,{'A':{'train_log2':1.}})

    def test_matched_denominator_cannot_be_scored_as_own_baseline(self):
        spec = dict(minutes=[0,1440],deprivation_hours=18,bolus_nM=1.56,reference='matched_PBS')
        doc = dict(series='Gross',rna_minutes=[0,1440],deprivation_hours=18,bolus_nM=1.56,
                   reference='own T0',models={})
        with self.assertRaisesRegex(ValueError,'denominator'):
            registered_forecast(doc,'Gross',spec,{'A':{'train_log2':1.}})

    def test_persistence_cannot_discard_endpoint_for_other_methods(self):
        observed = {'A':[0.,None,1.], 'B':[0.,.5,1.]}
        models = {'arm':{g:{'rna_fold':[1.,1.,2.]} for g in observed}}
        scores = score_subset(models,observed,list(observed),[2])
        self.assertEqual(scores['genes'], ['A','B'])
        self.assertEqual(scores['mae']['arm'],0.)
        self.assertEqual(scores['persistence_eligible']['genes'], ['B'])
        self.assertEqual(scores['persistence_eligible']['mae']['persistence'],.5)
