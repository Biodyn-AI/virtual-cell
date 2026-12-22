import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from score_flat90_reserve import author_mapping, reserve_models, zeisel_linear


class ReserveScore(unittest.TestCase):
    def test_mismatched_or_ambiguous_ids_do_not_acquire_rows(self):
        genes={'A':dict(id='ID1',accepted_symbols=['A','OLDA'],quarantine=None),
               'B':dict(id='ID2',accepted_symbols=['B'],quarantine=None),
               'CDH1':dict(id='ID3',accepted_symbols=['CDH1'],quarantine='conflict')}
        self.assertEqual(author_mapping([('ID1','OLDA'),('ID2','B'),('ID2','X'),('ID3','CDH1')],genes), {'A':'ID1'})

    def test_candidate_cannot_replace_a_frozen_arm(self):
        spec=dict(minutes=[0,15],deprivation_hours=18,bolus_nM=1.56,reference='own_0h')
        genes={'A':dict(train_log2=1)}
        parent=dict(series='test',rna_minutes=[0,15],deprivation_hours=18,bolus_nM=1.56,reference='own T0',
                    models={a:{'A':{'rna_fold':[1.,1.]}} for a in ('mixed_cycle_parent','flat90_shrunk','flat90_full')})
        with self.assertRaisesRegex(ValueError,'separate arm'):
            reserve_models(parent,dict(parent), 'flat90_shrunk','test',spec,genes)

    def test_interpolation_is_on_log_fold_and_requires_a_complete_curve(self):
        self.assertAlmostEqual(zeisel_linear([0,20,40],[0.,2.,0.],30,0.),2**.5)
        self.assertAlmostEqual(zeisel_linear([0,20,40],[0.,2.,None],30,1.),2**(15./1440))
