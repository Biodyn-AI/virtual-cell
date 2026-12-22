"""Keep actual SBML compartments separate from source/reference conventions."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "expression_quantity_audit", Path(__file__).parents[1] / "scripts/audit_expression_quantities.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_decay_coefficient_uses_actual_species_volume_not_input_table_volume():
    assert audit.decay_coefficient(0.02, 2, 2) == pytest.approx(0.02)
    assert audit.decay_coefficient(0.02, 2, 6) == pytest.approx(0.02 / 3)
    assert audit.decay_coefficient(0, 2, 6) == 0


@pytest.mark.parametrize("rate,extent_volume,species_volume", [(-1, 2, 2), (1, 0, 2), (1, 2, 0)])
def test_invalid_rate_or_volume_fails_before_interpretation(rate, extent_volume, species_volume):
    with pytest.raises(ValueError):
        audit.decay_coefficient(rate, extent_volume, species_volume)


def test_translation_extent_reports_all_three_distinct_quantity_bases():
    values = audit.translation_coefficients(12, 2, 3, 6, 9)
    assert values["per_actual_local_mrna_per_second"] == pytest.approx(2)
    assert values["protein_concentration_rate_per_mrna_concentration"] == pytest.approx(1)
    assert values["per_cytoplasmic_reference_mrna_per_second"] == pytest.approx(2 / 3)


def test_ratelaw_parameter_identity_comes_from_native_builder_row_order():
    rows = audit.parse_ratelaws("Rxn_name\tComp_correction\tRatelaw\n"
        "unrelated\tCytoplasm\t1\n"
        "vTL1\tNucleus\tkTL1_1*m_TP53*(EIF4E/(kTL1_2+EIF4E))\t140.7475\t100\n")
    assert rows[1]["native_parameter_ids"] == ["k2_1", "k2_2"]
    assert rows[1]["source_parameter_values"] == [140.7475, 100]
    assert rows[1]["mrna_names"] == ["m_TP53"]
