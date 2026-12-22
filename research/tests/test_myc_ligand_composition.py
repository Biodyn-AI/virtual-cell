import unittest
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from compare_myc_study_platforms import GROSS_CONDITIONS,TMT_CONDITIONS,COMMON,conditional_forecast
class TreatmentMetadataTest(unittest.TestCase):
    def test_distinct_single_tgfb_and_combination(self):
        self.assertEqual(GROSS_CONDITIONS['EGF_TGFB'],'TGFB')
        self.assertEqual(TMT_CONDITIONS['EGF_TGFB'],'egf_tgf')
        self.assertEqual(TMT_CONDITIONS['TGFB'],'tgf')
        self.assertNotIn('TGFB',COMMON)
        self.assertEqual(set(k for k in GROSS_CONDITIONS if '_' not in k),{'EGF','HGF','OSM','PBS'})
    def test_secondary_excludes_egf_component(self):
        early={k:0. for k in GROSS_CONDITIONS};late={k:(1. if 'EGF' in k else 0.) for k in early}
        case=conditional_forecast('EGF_BMP2',early,late,0.,['EGF','HGF','OSM'])
        self.assertEqual(case['references'],['HGF','OSM'])
        self.assertEqual(case['predicted_log2']['reference_time_change'],0.)
if __name__=='__main__':unittest.main()
