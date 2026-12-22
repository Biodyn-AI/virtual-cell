"""Exact source-inventory and ratio guards; no model/rate/solver calls."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('currency_audit',ROOT/'scripts/audit_ampk_currency_boundary.py')
audit=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(audit)


class CurrencyBoundary(unittest.TestCase):
    def test_three_weights_give_exact_named_source_derivatives(self):
        matrix=json.loads((ROOT/'results/ampk_rev1_static_source_audit_v1.json').read_text())['derivative_integer_coefficients']
        weights=audit.currency_weights(set(matrix))
        self.assertEqual(audit.weighted_derivative(matrix,weights['P_N']),{'Jgly':1,'Jhydro':-1,'Joxphos':1})
        self.assertEqual(audit.weighted_derivative(matrix,weights['P_A']),
            {**{f'J{i}':1 for i in range(7,14)},**{f'J{i}':-1 for i in range(14,18)}})
        self.assertEqual(audit.weighted_derivative(matrix,weights['P_R']),{'J18':1,'J19':1,'J20':1,'J21':-1})
        self.assertEqual(weights['P_N']['ATP_pAMPK'],3)
        self.assertEqual(weights['P_A']['ATP_pAMPK'],1)
        self.assertNotIn('CaMKK_act',set().union(*(set(w) for w in weights.values())))

    def test_integer_parser_cancels_source_AK_terms_exactly(self):
        node=ast.parse('-Jgly+2*JAK+Jhydro-JAK-JAK',mode='eval').body
        self.assertEqual(audit.linear_terms(node,{'Jgly','JAK','Jhydro'}),{'Jgly':-1,'Jhydro':1})
        for text in ['JAK*Jhydro','JAK/2','abs(JAK)']:
            with self.subTest(text=text),self.assertRaises(ValueError):
                audit.linear_terms(ast.parse(text,mode='eval').body,{'JAK','Jhydro'})

    def values(self):
        return {**{f'J{i}':2. for i in range(7,14)},
                **{f'J{i}':5. for i in range(18,21)},'Jhydro':7.}

    def test_sample_keeps_two_independent_symbolic_coefficients(self):
        result=audit.sample_ratios(self.values())
        self.assertEqual(result['status'],'defined')
        self.assertEqual(result['alpha'],2.)
        self.assertEqual(result['beta'],15/7)
        values=self.values()
        for i in range(18,21):values[f'J{i}']*=10
        changed=audit.sample_ratios(values)
        self.assertEqual(changed['alpha'],result['alpha'])
        self.assertEqual(changed['beta'],10*result['beta'])
        self.assertNotIn('rho',result)

    def test_nonpositive_hydrolysis_is_undefined_without_clamping(self):
        for denominator in [0.,-1.]:
            values=self.values();values['Jhydro']=denominator
            with self.subTest(denominator=denominator):
                result=audit.sample_ratios(values)
                self.assertEqual(result['status'],'undefined_nonpositive_hydrolysis')
                self.assertIsNone(result['alpha']);self.assertIsNone(result['beta'])
                self.assertEqual(result['Jhydro'],denominator)

    def test_nonfinite_input_and_missing_weight_identity_reject(self):
        values=self.values();values['J7']=float('nan')
        with self.assertRaises(ValueError):audit.sample_ratios(values)
        with self.assertRaises(ValueError):audit.currency_weights({'AMP','ATP'})


if __name__=='__main__':unittest.main()
