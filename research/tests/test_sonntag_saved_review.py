"""Manufactured MathML controls; no native model or source-function call."""
import importlib.util
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

PATH = Path(__file__).resolve().parents[1] / 'code_history/review_sonntag_saved_v1_metabolism.py'
SPEC = importlib.util.spec_from_file_location('saved_sonntag_review', PATH)
review = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(review)
NAMESPACE = 'http://www.w3.org/1998/Math/MathML'


def math(body):
    return ET.fromstring('<math xmlns="' + NAMESPACE + '">' + body + '</math>')


class InterpreterTests(unittest.TestCase):
    def test_local_function_binding_and_nary_product(self):
        definition = math('<lambda><bvar><ci>x</ci></bvar><bvar><ci>k</ci></bvar>'
                          '<apply><times/><ci>k</ci><ci>x</ci><cn>2</cn></apply></lambda>')
        functions = review.function_table([('f', definition)])
        call = math('<apply><times/><cn>3</cn><apply><ci>f</ci><ci>k</ci><ci>x</ci></apply></apply>')
        self.assertEqual(review.calculate(call, {'k': 5., 'x': 7.}, functions), 210.)

    def test_piecewise_is_lazy_and_uses_strict_time_boundary(self):
        piece = math('<piecewise><piece><cn>0</cn><apply><lt/><csymbol '
                     'definitionURL="http://www.sbml.org/sbml/symbols/time">time</csymbol>'
                     '<apply><minus/><cn>1</cn></apply></apply></piece><otherwise>'
                     '<piecewise><piece><cn>0</cn><apply><lt/><ci>time</ci><cn>0</cn></apply>'
                     '</piece><otherwise><cn>10</cn></otherwise></piecewise>'
                     '</otherwise></piecewise>')
        for t, expected in [(-2., 0.), (-1., 0.), (-.1, 0.), (0., 10.), (1., 10.)]:
            self.assertEqual(review.calculate(piece, {'time': t}, {}), expected)
        lazy = math('<piecewise><piece><cn>5</cn><apply><lt/><cn>0</cn><cn>1</cn></apply>'
                    '</piece><otherwise><ci>unbound</ci></otherwise></piecewise>')
        self.assertEqual(review.calculate(lazy, {}, {}), 5.)

    def test_rejects_unknown_grammar_symbol_and_nonfinite_numbers(self):
        for body in ['<apply><divide/><cn>1</cn><cn>2</cn></apply>', '<ci>missing</ci>',
                     '<cn>nan</cn>', '<cn>inf</cn>', '<apply><times/><cn>1</cn></apply>',
                     '<csymbol definitionURL="untrusted">time</csymbol>']:
            with self.subTest(body=body), self.assertRaises((ValueError, KeyError)):
                review.calculate(math(body), {'time': 0.}, {})

    def test_function_has_no_global_capture_and_exact_arity(self):
        body = math('<lambda><bvar><ci>x</ci></bvar><apply><times/><ci>x</ci><ci>secret</ci></apply></lambda>')
        functions = review.function_table([('f', body)])
        with self.assertRaises(KeyError):
            review.calculate(math('<apply><ci>f</ci><cn>2</cn></apply>'), {'secret': 9.}, functions)
        with self.assertRaises(ValueError):
            review.calculate(math('<apply><ci>f</ci><cn>2</cn><cn>3</cn></apply>'), {}, functions)

    def test_rejects_bad_function_shape_and_recursive_depth(self):
        for body in ['<lambda><bvar><ci>x</ci></bvar><bvar><ci>x</ci></bvar><ci>x</ci></lambda>',
                     '<cn>2</cn>']:
            with self.assertRaises(ValueError):
                review.function_table([('f', math(body))])
        body = math('<lambda><bvar><ci>x</ci></bvar><apply><ci>f</ci><ci>x</ci></apply></lambda>')
        with self.assertRaises(ValueError):
            review.calculate(math('<apply><ci>f</ci><cn>2</cn></apply>'), {}, review.function_table([('f', body)]))


if __name__ == '__main__':
    unittest.main()
