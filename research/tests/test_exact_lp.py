"""Synthetic exact-LP adapter controls; no biological model is solved."""

from fractions import Fraction as F
import os
from pathlib import Path
import tempfile
import unittest

from vhcell.exact_lp import (
    canonical_program, format_lp, parse_solution, certify_optimal, solve_exact,
)


OPTIMAL = """status = OPTIMAL
status OPTIMAL
 Value = 3
VARS:
x0 = 1
x1 = 1
REDUCED COST:
PI:
r0 = 3/2
r1 = -1/2
SLACK:
"""


class ExactLPTests(unittest.TestCase):
    def problem(self):
        return canonical_program([[1,1],[1,-1]], [2,0], [1,2],
                                 [(0,None),(0,None)], ['L','E'])

    def test_binary64_coefficients_are_preserved_exactly(self):
        problem = canonical_program([[.1,F(1,3)]], [F(7,9)], [.3,0],
                                    [(0,None),(0,0)], ['E'])
        self.assertEqual(problem['matrix'][0][0], F(*(.1).as_integer_ratio()))
        self.assertNotEqual(problem['matrix'][0][0], F(1,10))
        self.assertEqual(problem['objective'][0], F(*(.3).as_integer_ratio()))
        text = format_lp(problem)
        self.assertIn('3602879701896397/36028797018963968 x0', text)
        self.assertIn('1/3 x1', text)
        self.assertIn('7/9', text)
        self.assertIn('0 <= x1 <= 0', text)

    def test_exact_primal_dual_certificate(self):
        parsed = parse_solution(OPTIMAL, 2, 2)
        certificate = certify_optimal(self.problem(), parsed)
        self.assertEqual(parsed['primal'], (F(1),F(1)))
        self.assertEqual(parsed['prices'], (F(3,2),F(-1,2)))
        self.assertEqual(certificate['primal_objective'], F(3))
        self.assertEqual(certificate['dual_upper_bound'], F(3))
        self.assertTrue(certificate['certified_optimal'])

    def test_bound_contribution_and_implicit_fixed_zero(self):
        problem = canonical_program([[0,0]], [1], [2,0], [(0,3),(0,0)], ['L'])
        text = OPTIMAL.replace('Value = 3','Value = 6').replace('x0 = 1\nx1 = 1','x0 = 3')
        text = text.replace('REDUCED COST:\n','REDUCED COST:\nx0 = 2\n').replace('r0 = 3/2\nr1 = -1/2\n','')
        parsed = parse_solution(text, 2, 1)
        self.assertEqual(parsed['primal'][1], 0)
        self.assertEqual(certify_optimal(problem, parsed)['dual_upper_bound'], 6)

    def test_infeasible_unbounded_and_unknown_statuses_stay_distinct(self):
        for status in ['INFEASIBLE','UNBOUNDED']:
            with self.subTest(status=status):
                parsed = parse_solution('status = '+status+'\n', 1, 1)
                self.assertEqual(parsed['status'], status.lower())
                self.assertFalse(parsed['certified_optimal'])
                self.assertIsNone(parsed['primal'])
        for text in ['status = UNDEFINED\n','status = NOT_SOLVED\n','',
                     'status = INFEASIBLE\nstatus UNBOUNDED\n']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_solution(text, 1, 1)

    def test_malformed_or_inconsistent_solution_fails_closed(self):
        cases = [OPTIMAL.replace('status OPTIMAL','status INFEASIBLE'),
                 OPTIMAL.replace('PI:\n',''),
                 OPTIMAL.replace('x0 = 1','x0 = 1\nx0 = 1'),
                 OPTIMAL.replace('x0 = 1','x9 = 1'),
                 OPTIMAL.replace('x0 = 1','x0 = nan'),
                 OPTIMAL.replace('Value = 3','Value = 3\n Value = 3')]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_solution(text, 2, 2)

    def test_wrong_primal_price_reduced_cost_or_gap_is_rejected(self):
        for before, after in [('x0 = 1','x0 = 2'),('r0 = 3/2','r0 = -3/2'),
                              ('Value = 3','Value = 4'),
                              ('REDUCED COST:\n','REDUCED COST:\nx0 = 1\n')]:
            with self.subTest(after=after), self.assertRaises(ValueError):
                certify_optimal(self.problem(), parse_solution(OPTIMAL.replace(before,after),2,2))

    def test_invalid_inputs_are_rejected_without_loading_solver(self):
        for number in [True,float('inf'),float('nan'),1+0j,'1/3']:
            with self.subTest(number=number), self.assertRaises(ValueError):
                canonical_program([[number]],[0],[1],[(0,None)],['E'])
        for matrix,rhs,obj,bounds,senses in [([[1,2]],[0],[1],[(0,1)],['E']),
              ([[1]],[0],[1],[(2,1)],['E']), ([[1]],[0],[1],[(0,1)],['X']),
              ([[1]],[0],[1],[(0,10**150)],['E'])]:
            with self.subTest(matrix=matrix,bounds=bounds,senses=senses), self.assertRaises(ValueError):
                canonical_program(matrix,rhs,obj,bounds,senses)


@unittest.skipUnless(os.environ.get('VHCELL_QSOPT_TOOL'), 'isolated tool requested explicitly')
class NativeExactLPMicrotests(unittest.TestCase):
    def run_problem(self, name, problem):
        tool = Path(os.environ['VHCELL_QSOPT_TOOL'])
        retain = os.environ.get('VHCELL_EXACT_LP_TEST_ROOT')
        if retain:
            destination = Path(retain)/name
            return solve_exact(problem, tool, destination)
        with tempfile.TemporaryDirectory() as directory:
            return solve_exact(problem, tool, Path(directory)/name)

    def test_native_exact_optimum_with_equality(self):
        problem = canonical_program([[1,1],[1,-1]], [2,0], [1,2],
                                    [(0,None),(0,None)], ['L','E'])
        result = self.run_problem('equality',problem)
        self.assertEqual(result['primal'], (F(1),F(1)))
        self.assertEqual(result['certificate']['primal_objective'], F(3))

    def test_native_tiny_demand_large_integer_and_inactive_zero(self):
        demand = F(1,10**27)
        problem = canonical_program([[1,0,0],[-108306,1,0]], [demand,0], [0,1,0],
                                    [(0,None),(0,None),(0,0)], ['E','E'])
        result = self.run_problem('tiny_demand',problem)
        self.assertEqual(result['primal'], (demand,108306*demand,F(0)))
        self.assertEqual(result['certificate']['dual_upper_bound'],108306*demand)

    def test_native_binary64_and_fraction_round_trip(self):
        problem = canonical_program([[.1,0],[0,1]], [F(1,3),F(1,7)], [1,1],
                                    [(0,None),(0,None)], ['E','E'])
        result = self.run_problem('binary64',problem)
        self.assertEqual(result['primal'], (F(1,3)/F(*(.1).as_integer_ratio()),F(1,7)))

    def test_native_infeasible_has_no_exported_farkas_certificate(self):
        problem = canonical_program([[1],[1]], [1,0], [1], [(0,None)], ['G','L'])
        result = self.run_problem('infeasible',problem)
        self.assertEqual(result['status'],'infeasible')
        self.assertIsNone(result['certificate'])

    def test_native_unbounded_has_no_exported_ray_certificate(self):
        problem = canonical_program([[0]], [0], [1], [(0,None)], ['E'])
        result = self.run_problem('unbounded',problem)
        self.assertEqual(result['status'],'unbounded')
        self.assertIsNone(result['certificate'])

    def test_native_greater_equal_and_free_variable(self):
        problem = canonical_program([[1,0],[0,1]], [2,-1], [-1,0],
                                    [(0,None),(None,None)], ['G','E'])
        result = self.run_problem('free_variable',problem)
        self.assertEqual(result['primal'], (F(2),F(-1)))
        self.assertEqual(result['certificate']['primal_objective'],F(-2))

    def test_native_upper_only_and_negative_finite_bounds(self):
        problem = canonical_program([[1,1]], [0], [1,-1],
                                    [(None,-2),(-3,-1)], ['L'])
        result = self.run_problem('negative_bounds',problem)
        self.assertEqual(result['primal'], (F(-2),F(-3)))
        self.assertEqual(result['certificate']['dual_upper_bound'],F(1))


if __name__ == '__main__':
    unittest.main()
