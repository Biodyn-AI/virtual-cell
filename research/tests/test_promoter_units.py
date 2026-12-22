"""Independent mathematical contract for converting promoter density rates."""

import unittest

from vhcell.promoter_units import concentration_rhs, conserved_promoter_solution


class PromoterUnitContractTests(unittest.TestCase):
    def test_extent_rate_needs_volume_to_preserve_per_second_concentration_kinetics(self):
        # k_on*inactive - k_off*active = 0.1*0.7 - 0.2*0.3 = 0.01.
        self.assertAlmostEqual(concentration_rhs(0.3, 0.7, 0.1, 0.2, 2, False), 0.005)
        self.assertAlmostEqual(concentration_rhs(0.3, 0.7, 0.1, 0.2, 5, False), 0.002)
        self.assertAlmostEqual(concentration_rhs(0.3, 0.7, 0.1, 0.2, 2, True), 0.01)
        self.assertAlmostEqual(concentration_rhs(0.3, 0.7, 0.1, 0.2, 5, True), 0.01)

    def test_analytic_two_state_solution_conserves_promoter_total(self):
        active, inactive = conserved_promoter_solution(0, 1, 0.1, 0.2, 0)
        self.assertEqual((active, inactive), (0, 1))
        active, inactive = conserved_promoter_solution(0, 1, 0.1, 0.2, 1000)
        self.assertAlmostEqual(active, 1 / 3)
        self.assertAlmostEqual(active + inactive, 1)


if __name__ == "__main__":
    unittest.main()
