"""An exact coordinate change must preserve fitted dynamics and quantity kinds."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.sparse import csr_matrix

from vhcell.expression_amounts import AmountCoordinates, AmountRHS


def coordinates():
    return AmountCoordinates(["m_X", "P", "ag_X", "ig_X"],
        ["Nucleus", "Nucleus", "Nucleus", "Nucleus"],
        {"Cytoplasm": 6, "Nucleus": 2}, [3, 1, 0.03, 0.07], {"m_X"},
        promoter_conservation_verified=True)


def test_rna_reference_moles_are_separate_from_local_amount_and_promoter_fractions():
    mapping = coordinates()
    np.testing.assert_allclose(mapping.scales, [6e-9, 2e-9, 10, 10])
    np.testing.assert_allclose(mapping.encode([3, 1, 0.03, 0.07]), [18e-9, 2e-9, 0.3, 0.7])
    assert not mapping.metadata[0]["matches_actual_local_amount"]
    assert mapping.metadata[1]["matches_actual_local_amount"]
    assert mapping.metadata[2]["quantity_kind"] == "effective_promoter_fraction"
    assert mapping.metadata[0]["extent_to_coordinate_factor"] == pytest.approx(3e-9)


def test_cytoplasmic_rna_reference_amount_is_the_actual_declared_amount():
    mapping = AmountCoordinates(["m_PTEN", "PTEN"], ["Cytoplasm", "Cytoplasm"],
                                {"Cytoplasm": 5.25e-12}, [0.007273705, 2.32], {"m_PTEN"})
    assert mapping.metadata[0]["matches_actual_local_amount"]
    np.testing.assert_allclose(mapping.encode([1, 1]), [5.25e-21, 5.25e-21])


def test_zero_promoter_pool_is_not_given_an_invented_fraction_or_dna_count():
    mapping = AmountCoordinates(["ag_X", "ig_X"], ["Cytoplasm"] * 2,
                                {"Cytoplasm": 1}, [0, 0], set(), promoter_conservation_verified=True)
    np.testing.assert_array_equal(mapping.scales, [1, 1])
    assert mapping.metadata[0]["quantity_kind"] == "zero_pool_native_promoter_coordinate"


def test_fraction_label_requires_independent_stoichiometric_conservation_proof():
    with pytest.raises(ValueError, match="conservation"):
        AmountCoordinates(["ag_X", "ig_X"], ["Cytoplasm"] * 2,
                          {"Cytoplasm": 1}, [0.03, 0.07], set())


def test_roundtrip_trajectory_preserves_negative_values_without_clipping():
    mapping = coordinates()
    values = np.array([[3, 1, 0.03, 0.07], [-1e-12, 2, 0.04, 0.06]])
    np.testing.assert_allclose(mapping.decode(mapping.encode(values)), values, rtol=1e-15, atol=0)
    assert mapping.decode(mapping.encode(values))[1, 0] < 0


def test_jacobian_and_absolute_tolerances_follow_diagonal_similarity_transform():
    mapping = coordinates()
    source = np.array([[-0.2, 0, 1, 0], [0.2, -0.1, 0, 0], [0, 0, -0.2, 0.1], [0, 0, 0.2, -0.1]])
    expected = mapping.scales[:, None] * source / mapping.scales[None, :]
    np.testing.assert_allclose(mapping.push_jacobian(csr_matrix(source)).toarray(), expected)
    np.testing.assert_allclose(mapping.scaled_atol(1e-12), mapping.scales * 1e-12)


def test_reparameterized_ode_matches_analytic_concentration_solution():
    class Native:
        species = ("m_X", "P")
        initial_state = np.array([3.0, 1.0])
        sparsity = csr_matrix([[True, False], [True, False]])
        calls = 0

        def __call__(self, time, values):
            self.calls += 1
            return np.array([-0.2 * values[0], 0.2 * values[0]])

    mapping = AmountCoordinates(["m_X", "P"], ["Nucleus", "Nucleus"],
        {"Cytoplasm": 6, "Nucleus": 2}, [3, 1], {"m_X"})
    adapter = AmountRHS(Native(), mapping)
    times = np.linspace(0, 3, 21)
    solution = solve_ivp(adapter, (0, 3), adapter.initial_state, method="BDF", t_eval=times,
                         rtol=1e-9, atol=mapping.scaled_atol(1e-11))
    assert solution.success
    decoded = mapping.decode(solution.y.T)
    expected_a = 3 * np.exp(-0.2 * times)
    np.testing.assert_allclose(decoded[:, 0], expected_a, rtol=2e-8, atol=1e-10)
    np.testing.assert_allclose(decoded[:, 1], 4 - expected_a, rtol=2e-8, atol=1e-10)


@pytest.mark.parametrize("bad", [[1, 2], [np.nan, 1, 0, 0]])
def test_shape_or_nonfinite_coordinates_fail_before_native_execution(bad):
    with pytest.raises(ValueError):
        coordinates().decode(bad)


def test_sbml_fraction_conservation_rejects_a_gene_birth_reaction():
    pytest.importorskip("libsbml")
    from vhcell.expression_amounts import coordinates_from_sbml
    sbml = '''<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="fixture">
    <listOfCompartments><compartment id="Cytoplasm" size="2" constant="true"/></listOfCompartments>
    <listOfSpecies><species id="ag_X" compartment="Cytoplasm" initialConcentration="0.03" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    <species id="ig_X" compartment="Cytoplasm" initialConcentration="0.07" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/></listOfSpecies>
    <listOfReactions><reaction id="birth" reversible="false"><listOfProducts><speciesReference species="ag_X" stoichiometry="1" constant="true"/></listOfProducts>
    <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><cn>1</cn></math></kineticLaw></reaction></listOfReactions></model></sbml>'''
    with pytest.raises(ValueError, match="conservation"):
        coordinates_from_sbml(sbml, ["ag_X", "ig_X"], [0.03, 0.07], set())


def test_sbml_species_conversion_factor_cannot_bypass_conservation_guard():
    libsbml = pytest.importorskip("libsbml")
    from vhcell.expression_amounts import coordinates_from_sbml
    document = libsbml.SBMLDocument(3, 2)
    model = document.createModel()
    model.setId("conversion_fixture")
    compartment = model.createCompartment()
    compartment.setId("Cytoplasm")
    compartment.setSize(1)
    compartment.setConstant(True)
    factor = model.createParameter()
    factor.setId("factor")
    factor.setValue(2)
    factor.setConstant(True)
    for name in ["ag_X", "ig_X"]:
        species = model.createSpecies()
        species.setId(name)
        species.setCompartment("Cytoplasm")
        species.setInitialConcentration(.05)
        species.setHasOnlySubstanceUnits(False)
        species.setBoundaryCondition(False)
        species.setConstant(False)
    model.getSpecies("ag_X").setConversionFactor("factor")
    with pytest.raises(ValueError, match="Conversion factors"):
        coordinates_from_sbml(libsbml.writeSBMLToString(document), ["ag_X", "ig_X"], [.05, .05], set())
