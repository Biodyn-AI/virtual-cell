"""Formal algebra fixtures only: never evaluate a model or a rate."""
import ast
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_ampk_lumping import polynomial,combine,rank,dependencies


class LumpingAlgebra(unittest.TestCase):
    def test_binding_factorization_and_unequal_rate_counterexample(self):
        a='on*A*U0-off*B0+on*A*P-off*Bp'
        b='on*A*(U0+P)-off*(B0+Bp)'
        self.assertEqual(polynomial(ast.parse(a,mode='eval').body),polynomial(ast.parse(b,mode='eval').body))
        unequal=a.replace('on*A*P','other_on*A*P')
        self.assertNotEqual(polynomial(ast.parse(unequal,mode='eval').body),polynomial(ast.parse(b,mode='eval').body))

    def test_phosphorylation_cancels_only_when_both_forms_are_summed(self):
        rows={'u':{'bind':-1,'phos':-1},'p':{'bind_p':-1,'phos':1}}
        self.assertEqual(combine(rows,{'u':1,'p':1}),{'bind':-1,'bind_p':-1})
        changed={'u':rows['u'],'p':dict(rows['p'],phos=2)}
        self.assertIn('phos',combine(changed,{'u':1,'p':1}))

    def test_hidden_local_dependency_is_expanded(self):
        local={'hidden':ast.parse('reporter*2',mode='eval').body,
               'J':ast.parse('hidden+A',mode='eval').body}
        self.assertEqual(dependencies(local['J'],local,{'A','reporter'}),{'A','reporter'})

    def test_rank_distinguishes_independent_constraints(self):
        self.assertEqual(rank([[1,0,1],[0,1,1]]),2)
        self.assertEqual(rank([[1,0,1],[2,0,2]]),1)
        with self.assertRaises(ValueError):polynomial(ast.parse('A/B',mode='eval').body)


if __name__=='__main__':unittest.main()
