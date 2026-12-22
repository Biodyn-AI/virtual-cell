"""Analytic controls for the isolated Co2024 normalized scalar ROS equation."""

import unittest

import numpy as np

from vhcell.ferroptosis_scalar import (
    ROSParameters, erastin_stimulus, nonnegative_steady_states,
    reaction_derivative, reaction_rate, source_branches, source_stimulus_grid,
    integrate_scalar,
)


class ScalarROSTests(unittest.TestCase):
    def test_source_rhs_values_and_zero_derivative(self):
        parameters = ROSParameters(stimulus=0.)
        self.assertEqual(float(reaction_rate(0., parameters)), .1)
        self.assertAlmostEqual(float(reaction_rate(1., parameters)), .1-.26+.6-1.5*8/9)
        self.assertAlmostEqual(float(reaction_derivative(0., parameters)), -.26-1.5)

    def test_analytic_derivative_matches_independent_differences(self):
        for exponent in [1, 2, 3]:
            parameters = ROSParameters(n_positive=exponent, stimulus=2.5)
            for value in [.1, .7, 2.3, 4.8]:
                step = 1e-5
                observed = (reaction_rate(value+step, parameters)-reaction_rate(value-step, parameters))/(2*step)
                self.assertAlmostEqual(float(observed), float(reaction_derivative(value, parameters)), delta=2e-8)

    def test_zero_feedback_is_exact_linear_control(self):
        parameters = ROSParameters(basal=.4, decay=.2, positive=0., negative=0.)
        np.testing.assert_allclose(nonnegative_steady_states(parameters), [2.], atol=1e-12, rtol=0)
        self.assertAlmostEqual(float(reaction_derivative(2., parameters)), -.2)

    def test_three_known_roots_and_stability(self):
        # With negative feedback zero and n=2, clearing the positive Hill
        # denominator gives -(x-a)(x-b)(x-c). Choose ab+ac+bc=1.
        a, b, c = .1, .2, 49/15
        basal = a*b*c
        parameters = ROSParameters(basal=basal, decay=1., negative=0.,
            positive=a+b+c-basal, n_positive=2, K_positive=1.)
        roots = nonnegative_steady_states(parameters)
        np.testing.assert_allclose(roots, [a, b, c], atol=2e-11, rtol=0)
        np.testing.assert_array_equal(np.sign(reaction_derivative(roots, parameters)), [-1, 1, -1])

    def test_zero_root_and_positive_root_are_both_retained(self):
        # Synthetic n=m=1 control: f=x(1-x)/(1+x).
        parameters = ROSParameters(basal=0., decay=1., positive=3., negative=1.,
            K_positive=1., K_negative=1., n_positive=1, n_negative=1)
        np.testing.assert_allclose(nonnegative_steady_states(parameters), [0., 1.], atol=1e-12, rtol=0)

    def test_near_multiple_root_is_not_silently_merged(self):
        # f=-x(x-1)^2/(1+x^2): x=1 is a fold, outside the resolved
        # simple-root contract. Do not turn a numerical split into branches.
        parameters = ROSParameters(basal=0., decay=1., positive=2., negative=0.,
            K_positive=1., n_positive=2)
        with self.assertRaisesRegex(ValueError, 'multiple|hyperbolic|bracket'):
            nonnegative_steady_states(parameters)

    def test_source_branch_masking_is_distinct_from_stability(self):
        for value, low, high in [(.5, .5, np.nan), (1.5, np.nan, 1.5), (1., 1., 1.)]:
            with self.subTest(value=value):
                result = source_branches([value])
                np.testing.assert_equal([result['LSS'], result['HSS']], [low, high])
                self.assertTrue(np.isnan(result['USS']))
                self.assertEqual(result['nSS'], 1)
        self.assertEqual(source_branches([.1, .5, 2.]), {'LSS':.1, 'USS':.5, 'HSS':2., 'nSS':3})
        # The source treats the full high-low spread below1e-4 as one
        # branch even when multiple distinct numerical roots were found.
        collapsed = source_branches([.5, .50002, .50004])
        self.assertEqual(collapsed['LSS'], .5)
        self.assertEqual(collapsed['nSS'], 1)
        self.assertTrue(np.isnan(collapsed['USS']) and np.isnan(collapsed['HSS']))
        # The native code masks HSS using the already-masked LSS, rather
        # than HSS itself. Preserve this order at a cluster spanning1.
        crossing = source_branches([.99998, 1., 1.00002])
        self.assertEqual(crossing['LSS'], .99998)
        self.assertTrue(np.isnan(crossing['HSS']))
        with self.assertRaises(ValueError):
            source_branches([0., 1.])

    def test_erastin_input_is_the_source_code_mapping(self):
        np.testing.assert_allclose(erastin_stimulus([0., 3., 10.]), [0., 5., 100/13], rtol=1e-15)
        with self.assertRaises(ValueError):
            erastin_stimulus(-1.)

    def test_registered_source_input_grid_is_complete_and_ordered(self):
        grid = source_stimulus_grid()
        self.assertEqual(len(grid), 3143)
        self.assertEqual(grid[0], 0.)
        self.assertEqual(grid[-1], 9.9)
        self.assertTrue(np.all(np.diff(grid) > 0))
        for value in [3., 6.25, 100/13]:
            self.assertTrue(np.any(abs(grid-value) < 1e-14))

    def test_ode_has_an_independent_analytic_linear_limit(self):
        parameters = ROSParameters(basal=.4, decay=.2, positive=0., negative=0.)
        times = np.linspace(0., 10., 31)
        expected = 2.+(.7-2.)*np.exp(-.2*times)
        for method in ['RK45', 'BDF']:
            with self.subTest(method=method):
                observed = integrate_scalar(parameters, .7, times, method=method, rtol=1e-9)
                np.testing.assert_allclose(observed, expected, atol=2e-8, rtol=2e-8)
        for grid in [[1.,2.], [0.,0.], [[0.,1.]], [0.,np.inf]]:
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                integrate_scalar(parameters, .7, grid)

    def test_invalid_parameters_and_nonphysical_state_fail_closed(self):
        for changes in [{'decay':0.}, {'basal':-.1}, {'K_positive':0.},
                        {'stimulus':-1.}, {'stimulus':10.}, {'positive':np.nan},
                        {'n_positive':1.5}, {'n_negative':True}]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                ROSParameters(**changes)
        for value in [-.1, np.nan, np.inf, 1+1j]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                reaction_rate(value, ROSParameters())


if __name__ == '__main__':
    unittest.main()
