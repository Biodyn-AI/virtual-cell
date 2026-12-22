import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from summarize_flat90_evidence import summarize


class GeneEvidenceTest(unittest.TestCase):
    def test_recovers_every_registered_denominator_and_win_count(self):
        report=summarize()
        self.assertEqual(len(report['genes']),90)
        self.assertEqual(report['genes']['CDH1']['measurements'],{})
        expected={'Koberlin_9h':(88,63),'Gross_24h_fresh':(50,44),'Kiselev_early':(87,58),
                  'Lauriola_early':(88,50),'Baillo_withdrawal':(89,53)}
        for assay,counts in expected.items():
            actual=report['cohorts'][assay]
            self.assertEqual((actual['n'],actual['improved']),counts)
