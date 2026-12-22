import importlib.util
from pathlib import Path
import unittest
import xml.etree.ElementTree as E

p=Path(__file__).resolve().parents[1]/'scripts/replay_pancreas_saved_v2.py'
s=importlib.util.spec_from_file_location('replay',p);r=importlib.util.module_from_spec(s);s.loader.exec_module(r)


class ReplayTests(unittest.TestCase):
    def test_numeric_and_lazy_branches(self):
        def evaluate(body):
            return r.calculate(E.fromstring('<math xmlns="http://www.w3.org/1998/Math/MathML">'+body+'</math>'),lambda k:2.)
        self.assertEqual(evaluate('<cn type="e-notation">1<sep/>-8</cn>'),1e-8)
        self.assertEqual(evaluate('<apply><power/><ci>x</ci><cn>3</cn></apply>'),8.)
        self.assertEqual(evaluate('<piecewise><piece><apply><divide/><cn>1</cn><cn>0</cn></apply><apply><lt/><cn>2</cn><cn>1</cn></apply></piece><otherwise><cn>7</cn></otherwise></piecewise>'),7.)


if __name__=='__main__':unittest.main()
