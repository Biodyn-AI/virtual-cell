"""Analytic checks for sparse integration without changing SBML mathematics."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

pytest.importorskip("roadrunner")
pytest.importorskip("libsbml")

from vhcell.signaling_sparse import (
    BoundedSparseJacobian, ConcentrationRHS, gene_pool_diagnostics,
    integrate_sparse, structural_sparsity, verify_sparsity,
)


TOY_SBML = '''<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
 <model id="time_transport" timeUnits="second" substanceUnits="mole" extentUnits="mole" volumeUnits="litre">
  <listOfUnitDefinitions><unitDefinition id="per_second_squared"><listOfUnits>
   <unit kind="second" exponent="-2" scale="0" multiplier="1"/>
  </listOfUnits></unitDefinition></listOfUnitDefinitions>
  <listOfCompartments>
   <compartment id="c1" size="2" constant="true"/>
   <compartment id="c2" size="4" constant="true"/>
  </listOfCompartments>
  <listOfSpecies>
   <species id="A" compartment="c1" initialConcentration="3" boundaryCondition="false" hasOnlySubstanceUnits="false" constant="false"/>
   <species id="B" compartment="c2" initialConcentration="0" boundaryCondition="false" hasOnlySubstanceUnits="false" constant="false"/>
  </listOfSpecies>
  <listOfParameters><parameter id="k" value="1" units="per_second_squared" constant="true"/></listOfParameters>
  <listOfReactions><reaction id="R" reversible="false" fast="false">
   <listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
   <listOfProducts><speciesReference species="B" stoichiometry="1" constant="true"/></listOfProducts>
   <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>k</ci><ci>c1</ci><ci>A</ci>
    <csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">time</csymbol>
   </apply></math></kineticLaw>
  </reaction></listOfReactions>
 </model>
</sbml>'''


def test_native_derivative_uses_concentrations_and_explicit_time():
    rhs = ConcentrationRHS(TOY_SBML)
    assert rhs.species == ("A", "B")
    # Reaction extent=2*3*2=12 mol/s; divide by each compartment's volume.
    np.testing.assert_allclose(rhs(2, np.array([3.0, 0.0])), [-6, 3])
    np.testing.assert_allclose(rhs(4, np.array([1.0, 2.0])), [-4, 2])
    # Setting the second state must not silently reset the first or use amounts.
    np.testing.assert_allclose(rhs(2, np.array([3.0, 100.0])), [-6, 3])


def test_structural_pattern_follows_explicit_state_order():
    pattern = structural_sparsity(TOY_SBML, ("B", "A"))
    np.testing.assert_array_equal(pattern.toarray(), [[False, True], [False, True]])
    with pytest.raises(ValueError, match="state"):
        structural_sparsity(TOY_SBML, ("A",))


def test_sparse_solver_matches_time_dependent_solution_and_amount_conservation():
    rhs = ConcentrationRHS(TOY_SBML)
    times = np.linspace(0, 2, 21)
    simulation = integrate_sparse(rhs, times, relative_tolerance=1e-9, absolute_tolerance=1e-12)
    assert simulation["success"]
    observed = simulation["trajectory"][:, 1:]
    expected_a = 3 * np.exp(-(times ** 2) / 2)
    np.testing.assert_allclose(observed[:, 0], expected_a, rtol=3e-8, atol=1e-10)
    np.testing.assert_allclose(observed[:, 1], 1.5 - expected_a / 2, rtol=3e-8, atol=1e-10)
    np.testing.assert_allclose(2 * observed[:, 0] + 4 * observed[:, 1], 6, atol=1e-10)


def test_finite_difference_audit_detects_an_omitted_dependency():
    rhs = ConcentrationRHS(TOY_SBML)
    complete = verify_sparsity(rhs, rhs.initial_state, 2, rhs.sparsity)
    assert complete["passed"]
    assert complete["columns_checked"] == 2
    broken = rhs.sparsity.copy()
    broken[1, 0] = False
    broken.eliminate_zeros()
    audit = verify_sparsity(rhs, rhs.initial_state, 2, broken)
    assert not audit["passed"]
    assert audit["violations"][0]["state"] == "B"
    assert audit["violations"][0]["dependency"] == "A"


def test_explicit_negative_initial_concentration_is_rejected():
    with pytest.raises(ValueError, match="initial concentration"):
        ConcentrationRHS(TOY_SBML, {"A": -1})


@pytest.mark.parametrize("grid", [np.array([[0, 1], [2, 3]]), [1, 2], [0, np.nan],
                                  [0, np.inf], [0, 1, 1], [0]])
def test_native_grid_must_be_finite_one_dimensional_and_start_at_zero(grid):
    rhs = ConcentrationRHS(TOY_SBML)
    with pytest.raises(ValueError, match="grid"):
        integrate_sparse(rhs, np.asarray(grid))


def test_rate_of_is_rejected_as_a_hidden_dependency():
    hidden = TOY_SBML.replace('<ci>k</ci><ci>c1</ci><ci>A</ci>', '''<ci>k</ci><ci>c1</ci>
      <apply><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/rateOf">rateOf</csymbol><ci>A</ci></apply>''')
    with pytest.raises(ValueError, match="Unsupported.*rateOf"):
        structural_sparsity(hidden, ("A", "B"))


def test_bounded_sparse_jacobian_matches_analytic_concentration_derivatives():
    rhs = ConcentrationRHS(TOY_SBML)
    state = np.array([3.0, 0.0])
    callback = BoundedSparseJacobian(rhs)
    np.testing.assert_allclose(callback(2, state).toarray(), [[-2, 0], [1, 0]], rtol=1e-8, atol=1e-10)
    np.testing.assert_array_equal(rhs.roadrunner.model.getFloatingSpeciesConcentrations(), state)
    simulation = integrate_sparse(rhs, np.linspace(0, 2, 21), relative_tolerance=1e-9,
                                  jacobian_mode="fixed")
    np.testing.assert_allclose(simulation["trajectory"][:, 1],
                               3 * np.exp(-np.linspace(0, 2, 21) ** 2 / 2), rtol=3e-8, atol=1e-10)


def test_grouped_fixed_steps_remain_finite_for_constant_zero_sensitivities():
    class ConstantRHS:
        # Overestimated diagonal dependencies with constant nonzero derivatives
        # exercise the zero-difference case that can grow adaptive step factors.
        sparsity = csr_matrix(np.eye(3, dtype=bool))

        def __call__(self, time, state):
            return np.array([3.0, 4.0, 5.0])

    callback = BoundedSparseJacobian(ConstantRHS())
    assert len(callback.groups) == 1
    for _ in range(350):
        np.testing.assert_array_equal(callback(2, np.zeros(3)).toarray(), np.zeros((3, 3)))


def test_column_coloring_never_combines_dependencies_sharing_an_equation():
    class CoupledRHS:
        sparsity = csr_matrix([[1, 0, 1], [1, 1, 0], [0, 1, 1]], dtype=bool)

        def __call__(self, time, state):
            a, b, c = state
            return np.array([a + c, a * b, b + c])

    callback = BoundedSparseJacobian(CoupledRHS())
    assert len(callback.groups) == 3
    np.testing.assert_allclose(callback(0, np.array([2.0, 3.0, 4.0])).toarray(),
                               [[1, 0, 1], [3, 2, 0], [0, 1, 1]], rtol=1e-7, atol=1e-8)


def test_gene_pool_conservation_requires_same_compartment_and_source_stoichiometry():
    source = TOY_SBML.replace('id="A"', 'id="ag_X"').replace('id="B"', 'id="ig_X"')
    source = source.replace('species="A"', 'species="ag_X"').replace('species="B"', 'species="ig_X"')
    source = source.replace('<ci>A</ci>', '<ci>ag_X</ci>')
    trajectory = np.array([[0, 3.0, 0.0], [1, 2.0, 1.0]])
    with pytest.raises(ValueError, match="compartment"):
        gene_pool_diagnostics(source, trajectory, ["time_s", "ag_X", "ig_X"])
    source = source.replace('id="ig_X" compartment="c2"', 'id="ig_X" compartment="c1"')
    assert gene_pool_diagnostics(source, trajectory, ["time_s", "ag_X", "ig_X"])["passed"]
    broken = trajectory.copy()
    broken[1, 2] += 0.01
    assert not gene_pool_diagnostics(source, broken, ["time_s", "ag_X", "ig_X"])["passed"]
    source = source.replace('species="ig_X" stoichiometry="1"', 'species="ig_X" stoichiometry="2"')
    with pytest.raises(ValueError, match="stoichiometry"):
        gene_pool_diagnostics(source, trajectory, ["time_s", "ag_X", "ig_X"])


@pytest.mark.parametrize("feature", ["variable_compartment", "dynamic_stoichiometry", "amount_state", "rule"])
def test_unsupported_semantics_fail_closed(feature):
    source = TOY_SBML
    if feature == "variable_compartment":
        source = source.replace('id="c1" size="2" constant="true"', 'id="c1" size="2" constant="false"')
    elif feature == "dynamic_stoichiometry":
        source = source.replace('stoichiometry="1" constant="true"', 'stoichiometry="1" constant="false"')
    elif feature == "amount_state":
        source = source.replace('hasOnlySubstanceUnits="false"', 'hasOnlySubstanceUnits="true"')
    else:
        source = source.replace('<listOfReactions>', '<listOfRules><rateRule variable="A"><math xmlns="http://www.w3.org/1998/Math/MathML"><cn>1</cn></math></rateRule></listOfRules><listOfReactions>')
    with pytest.raises(ValueError, match="Unsupported"):
        ConcentrationRHS(source)
