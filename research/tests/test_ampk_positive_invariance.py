"""Structural proof toys only; no source kinetics or numerical trajectory."""
import ast
from fractions import Fraction
import importlib.util
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('positivity_proof',ROOT/'scripts/certify_ampk_positive_invariance.py')
proof=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(proof)


def expression(text):return ast.parse(text,mode='eval').body


class PositiveInvariance(unittest.TestCase):
    def checker(self):
        return proof.SignProof({'x','ATP','ADP','PCr'}, {'k':2.,'K':3.},
                               {'TCr':39.,'n':2.568}, {})

    def test_MM_direction_is_nonnegative_and_zero_on_consumed_face(self):
        checker=self.checker();node=expression('k*x/(K+x)')
        self.assertEqual(checker.sign(node),'nonnegative')
        self.assertEqual(checker.sign(node,zero='x'),'zero')
        proof.certify_direction(checker,node,['x'])
        self.assertTrue(checker.denominators)

    def test_missing_substrate_factor_rejects_zero_face_claim(self):
        with self.assertRaisesRegex(ValueError,'zero face'):
            proof.certify_direction(self.checker(),expression('k/(K+x)'),['x'])

    def test_implicit_creatine_and_upper_boundary_are_structural(self):
        checker=self.checker();forward=expression('k*ATP*(self.TCr-PCr)/(1+PCr/K)')
        reverse=expression('k*ADP*PCr/(1+PCr/K)')
        self.assertEqual(checker.sign(forward,upper=True),'zero')
        self.assertEqual(checker.sign(reverse,upper=True),'nonnegative')
        self.assertEqual(checker.sign(reverse,zero='PCr'),'zero')

    def test_positive_denominators_are_required_not_sampled(self):
        for text in ['x/x','x/(K-x)','abs(x)']:
            with self.subTest(text=text),self.assertRaises(ValueError):self.checker().sign(expression(text))
        with self.assertRaises(ValueError):proof.SignProof({'x'},{'K':0.},{'n':2.568},{})

    def test_power_regularities_fail_closed(self):
        checker=self.checker()
        self.assertEqual(checker.sign(expression('(ADP/K)**self.n'),zero='ADP'),'zero')
        self.assertIn(2.568,checker.exponents)
        with self.assertRaises(ValueError):checker.sign(expression('x**.5'))
        with self.assertRaises(ValueError):proof.SignProof({'x'},{'K':1.},{'n':.5},{})

    def test_exact_integer_column_parser(self):
        self.assertEqual(proof.linear_terms(expression('J1-2*J2+J2'),{'J1','J2'}),{'J1':1,'J2':-1})
        with self.assertRaises(ValueError):proof.linear_terms(expression('J1*J2'),{'J1','J2'})

    def test_every_coordinate_needs_finite_inventory_or_creatine_bound(self):
        result=proof.coordinate_bounds(['x','y','PCr'],{'a':{'x':1,'y':2}}, {'a':Fraction(3)},Fraction(39))
        self.assertEqual(result,{'x':Fraction(3),'y':Fraction(3,2),'PCr':Fraction(39)})
        with self.assertRaises(ValueError):proof.coordinate_bounds(['x','z'],{'a':{'x':1}},{'a':Fraction(3)},Fraction(39))
        with self.assertRaises(ValueError):
            proof.coordinate_bounds(['x','y'],{'a':{'x':1,'y':-1},'b':{'y':1}},
                                    {'a':Fraction(1),'b':Fraction(1)},Fraction(39))


if __name__=='__main__':unittest.main()
