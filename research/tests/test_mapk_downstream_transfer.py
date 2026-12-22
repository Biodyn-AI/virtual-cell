from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from score_mapk_downstream_transfer import read_transcript_panel


class DownstreamTest(unittest.TestCase):
    def test_matches_physical_reference_and_positive_clocks(self):
        kies={'genes':{'G':{'observed_log2':[0.,1.,2.]},'H':{'observed_log2':[None,None,None]}}}
        carr={'genes':{'G':{'eligible':True,'observed':{'guide_balanced':[0.,3.,4.]}},
                       'H':{'eligible':False,'observed':{'guide_balanced':[0.,2.,3.]}}}}
        self.assertEqual(read_transcript_panel(kies,'Kiselev'),{'G':[1.,2.]})
        self.assertEqual(read_transcript_panel(carr,'Carrera'),{'G':[3.,4.]})
        with self.assertRaises(ValueError):
            read_transcript_panel(kies,'unknown')
