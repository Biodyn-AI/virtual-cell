"""Synthetic fixtures for nonexecuting BNGL inventory extraction."""
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('audit',Path(__file__).resolve().parents[1]/'scripts/audit_szymanska_static_v1.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)

class StaticInventoryTests(unittest.TestCase):
    def test_comments_are_not_commands(self):
        source=b'# unknown encoding \xff\r\nbegin model\nbegin parameters\np9 0 # note\nend parameters\nend model\n# ignored\nsaveConcentrations()\n'
        blocks,actions=audit.inventory(source)
        self.assertEqual(blocks,{'parameters':['p9 0']})
        self.assertEqual(actions,['saveConcentrations()'])
    def test_unmatched_block_fails(self):
        with self.assertRaises(ValueError):audit.inventory(b'begin parameters\np9 0\nend observables')
    def test_nonascii_executable_line_fails(self):
        with self.assertRaises(UnicodeDecodeError):audit.inventory(b'begin parameters\np9 \xff\nend parameters')
    def test_rule_counts_respect_complexes(self):
        lhs,rhs,rate,balanced=audit.rule('A(s!1).B(x!1)+C(z)->A(s!1).B(x!1)+C(z~P) p9')
        self.assertEqual(rate,'p9');self.assertTrue(balanced)
        self.assertEqual(lhs,{'A':1,'B':1,'C':1});self.assertEqual(lhs,rhs)
    def test_creation_is_detected(self):
        self.assertFalse(audit.rule('A(s)->A(s)+B(x) k')[3])

if __name__=='__main__':unittest.main()
