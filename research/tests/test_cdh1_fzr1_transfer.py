import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_cdh1_fzr1_transfer import TARGETS, projections


class IdentityTransferTest(unittest.TestCase):
    def test_anchor_and_independent_gene_signs(self):
        curves = projections({'CDH1':0.25,'FZR1':4.0},[0,720,1440,2880])
        self.assertEqual(curves['CDH1'],[0.,-0.5,-1.,-1.])
        self.assertEqual(curves['FZR1'],[0.,0.5,1.,1.])
        self.assertEqual(len(set(TARGETS.values())),2)
