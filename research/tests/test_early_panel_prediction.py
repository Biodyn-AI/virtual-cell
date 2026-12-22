import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from predict_early_panel_rna import predict
from score_flat90_transfer import RESULTS, read_json


class EmpiricalPanelTest(unittest.TestCase):
    def test_replays_two_sealed_forecasts_and_excludes_alias(self):
        archived=read_json(RESULTS/'flat90_zeisel_half_linear.json.gz')
        for accession,minutes in [('GSE69822',[0,15,40,90,180,300]),('GSE53405',[0,20,40,60,120,240])]:
            r=predict(minutes)
            self.assertEqual(len(r['genes']),89)
            self.assertIn('CDH1',r['excluded'])
            for gene,row in r['genes'].items():
                self.assertEqual(row['fold'],archived[accession][gene]['rna_fold'])
            self.assertEqual(r['genes']['RPTOR']['source'],'24 h training ramp')

    def test_invalid_times_and_unresolved_gene(self):
        for minutes in ([481],[-1],[float('nan')],[90,0],[]):
            with self.assertRaises(ValueError):
                predict(minutes)
        with self.assertRaises(ValueError):
            predict([10],['CDH1'])
