"""Physical and semantic checks required before coupling existing models."""

import math
import unittest

from vhcell.integration import PoolReference, audit_pool_merge, flux_to_concentration_rate


class FluxConversionTests(unittest.TestCase):
    def test_reference_unit_conversion(self):
        # One mmol per gram per hour in one gram / one liter is 1 mM/hour.
        rate = flux_to_concentration_rate(1.0, dry_mass_pg=1e12, volume_fl=1e15)
        self.assertAlmostEqual(rate, 1e-3 / 3600)

    def test_measured_dry_mass_is_an_explicit_context_assumption(self):
        # 397 pg/cell is documented in REGP; 2 pL is illustrative, not calibrated.
        rate = flux_to_concentration_rate(1.0, dry_mass_pg=397, volume_fl=2000)
        self.assertAlmostEqual(rate * 1e6, 55.138888888888886)

    def test_flux_sign_and_volume_scaling(self):
        forward = flux_to_concentration_rate(2.0, dry_mass_pg=397, volume_fl=2000)
        reverse = flux_to_concentration_rate(-2.0, dry_mass_pg=397, volume_fl=4000)
        self.assertAlmostEqual(reverse, -forward / 2)

    def test_nonphysical_or_nonfinite_values_are_rejected(self):
        for dry_mass_pg, volume_fl in [(0, 1), (-1, 1), (1, 0), (1, -1), (math.nan, 1), (1, math.inf)]:
            with self.subTest(dry_mass_pg=dry_mass_pg, volume_fl=volume_fl):
                with self.assertRaises(ValueError):
                    flux_to_concentration_rate(1.0, dry_mass_pg=dry_mass_pg, volume_fl=volume_fl)
        with self.assertRaises(ValueError):
            flux_to_concentration_rate(math.nan, dry_mass_pg=1, volume_fl=1)


class PoolOwnershipTests(unittest.TestCase):
    def reference(self, **changes):
        fields = dict(model="module_a", entity="CHEBI:15422", compartment="GO:0005829",
                      context="MCF10A:protocol_a", unit="mol/L", writes=True, fixed=False,
                      quantity_kind="physical_concentration")
        fields.update(changes)
        return PoolReference(**fields)

    def test_one_owner_and_one_reader_can_share_a_semantic_pool(self):
        references = [self.reference(), self.reference(model="module_b", writes=False)]
        self.assertEqual(audit_pool_merge(references), [])

    def test_multiple_pool_owners_are_rejected(self):
        issues = audit_pool_merge([self.reference(), self.reference(model="module_b")])
        self.assertIn("multiple_writers", {issue["code"] for issue in issues})

    def test_dynamic_pool_needs_an_owner(self):
        issues = audit_pool_merge([self.reference(writes=False),
                                   self.reference(model="module_b", writes=False)])
        self.assertIn("missing_writer", {issue["code"] for issue in issues})

    def test_cell_line_name_does_not_erase_protocol_difference(self):
        issues = audit_pool_merge([self.reference(), self.reference(model="module_b", writes=False,
                                                                  context="MCF10A:protocol_b")])
        self.assertIn("context_mismatch", {issue["code"] for issue in issues})

    def test_compartment_and_quantity_units_must_be_aligned_explicitly(self):
        for changes, expected in [({"compartment": "GO:0005759"}, "compartment_mismatch"),
                                  ({"unit": "mmol/gDW/h"}, "unit_mismatch"),
                                  ({"entity": "HGNC:391"}, "entity_mismatch")]:
            with self.subTest(changes=changes):
                issues = audit_pool_merge([self.reference(), self.reference(model="module_b", writes=False,
                                                                          **changes)])
                self.assertIn(expected, {issue["code"] for issue in issues})

    def test_fixed_pool_cannot_silently_become_a_dynamic_state(self):
        issues = audit_pool_merge([self.reference(), self.reference(model="module_b", writes=False,
                                                                  fixed=True)])
        self.assertIn("fixed_dynamic_conflict", {issue["code"] for issue in issues})

    def test_unknown_context_is_not_treated_as_a_match(self):
        with self.assertRaises(ValueError):
            self.reference(context="")

    def test_declared_unit_does_not_turn_effective_coordinates_into_a_physical_pool(self):
        # Both IFN source coordinates and promoter states illustrate why equal
        # printed concentration units do not establish a calibrated amount.
        for kind in ["effective_coordinate", "normalized_activity", "reporter_count",
                     "phenomenological_state", "unspecified"]:
            with self.subTest(kind=kind):
                issues = audit_pool_merge([self.reference(quantity_kind=kind),
                    self.reference(model="module_b", writes=False, quantity_kind=kind)])
                self.assertIn("nonphysical_quantity", {issue["code"] for issue in issues})

    def test_amount_and_concentration_need_an_explicit_conversion(self):
        issues = audit_pool_merge([self.reference(), self.reference(model="module_b", writes=False,
            quantity_kind="physical_amount")])
        self.assertIn("quantity_kind_mismatch", {issue["code"] for issue in issues})

    def test_quantity_kind_is_explicit_and_checked(self):
        for kind in ["", "looks_physical", None]:
            with self.subTest(kind=kind):
                with self.assertRaises(ValueError):
                    self.reference(quantity_kind=kind)


if __name__ == "__main__":
    unittest.main()
