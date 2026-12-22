"""Checks for the constraint manipulations used in metabolic reproductions."""

import pytest

cobra = pytest.importorskip("cobra")

from vhcell.metabolism import cap_uptake, close_uptakes, objective_interval, optimization_summary, perturbation_controls, structural_report, objective_matches_reference


def nutrient_model(*, reversed_exchange=False):
    """A one-nutrient model with an analytically known optimum of ten."""
    model = cobra.Model("nutrient_control")
    nutrient = cobra.Metabolite("nutrient_e", name="nutrient", compartment="e")
    exchange = cobra.Reaction("EX_nutrient", lower_bound=-10, upper_bound=1000)
    exchange.add_metabolites({nutrient: 1 if reversed_exchange else -1})
    if reversed_exchange:
        exchange.bounds = (-1000, 10)
    biomass = cobra.Reaction("biomass", lower_bound=0, upper_bound=1000)
    biomass.add_metabolites({nutrient: -1})
    model.add_reactions([exchange, biomass])
    model.objective = biomass
    model.solver = "glpk"
    return model


@pytest.mark.parametrize("reversed_exchange", [False, True])
def test_uptake_cap_respects_stoichiometric_direction(reversed_exchange):
    model = nutrient_model(reversed_exchange=reversed_exchange)
    cap_uptake(model.reactions.EX_nutrient, 3)
    assert model.slim_optimize() == pytest.approx(3)


@pytest.mark.parametrize("reversed_exchange", [False, True])
def test_closing_uptake_preserves_secretion_but_prevents_growth(reversed_exchange):
    model = nutrient_model(reversed_exchange=reversed_exchange)
    close_uptakes(model)
    assert model.slim_optimize() == pytest.approx(0)
    exchange = model.reactions.EX_nutrient
    assert exchange.lower_bound < 0 if reversed_exchange else exchange.upper_bound > 0


def test_objective_interval_restores_model_state():
    model = nutrient_model()
    original_direction = model.objective_direction
    interval = objective_interval(model)
    assert interval["minimum"]["objective"] == pytest.approx(0)
    assert interval["maximum"]["objective"] == pytest.approx(10)
    assert model.objective_direction == original_direction


def test_uptake_cap_never_relaxes_an_existing_bound():
    model = nutrient_model()
    cap_uptake(model.reactions.EX_nutrient, 20)
    assert model.slim_optimize() == pytest.approx(10)
    with pytest.raises(ValueError):
        cap_uptake(model.reactions.EX_nutrient, -1)


@pytest.mark.parametrize("reversed_exchange", [False, True])
def test_required_uptake_closure_is_infeasible_without_relaxing_measured_bounds(reversed_exchange):
    model = nutrient_model(reversed_exchange=reversed_exchange)
    exchange = model.reactions.EX_nutrient
    exchange.bounds = (1, 10) if reversed_exchange else (-10, -1)
    original_bounds = exchange.bounds
    with model:
        cap_uptake(exchange, 0)
        assert exchange.bounds == original_bounds
        result = optimization_summary(model)
        assert result["status"] == "infeasible"
        assert result["objective"] is None
    assert model.slim_optimize() == pytest.approx(10)


def test_missing_formula_does_not_count_as_mass_balanced():
    model = cobra.Model("unknown_chemistry")
    reactant = cobra.Metabolite("a_c", formula=None, charge=0, compartment="c")
    product = cobra.Metabolite("b_c", formula="C", charge=0, compartment="c")
    reaction = cobra.Reaction("internal_conversion")
    reaction.add_metabolites({reactant: -1, product: 1})
    model.add_reactions([reaction])
    report = structural_report(model)["mass_balance"]
    assert report["checked"] == 1
    assert report["uncheckable_count"] == 1
    assert report["unbalanced_count"] == 0


@pytest.mark.parametrize("summary, expected", [
    ({"status": "optimal", "objective": 1.9021981040402272}, True),
    ({"status": "optimal", "objective": 1.8}, False),
    ({"status": "infeasible", "objective": None}, False),
    ({"status": "time_limit", "objective": 1.9022}, False),
])
def test_reference_regression_requires_a_matching_optimal_objective(summary, expected):
    assert objective_matches_reference(summary, 1.9022, absolute_tolerance=5e-5) is expected


def test_gene_control_can_use_an_explicit_stable_identifier_without_renaming_genes():
    model = nutrient_model()
    model.reactions.biomass.gene_reaction_rule = "ENSG_TEST"
    gene = model.genes.get_by_id("ENSG_TEST")
    original_name = gene.name
    controls = perturbation_controls(model, ("TARGET",), gene_id_map={"TARGET": "ENSG_TEST"})
    assert controls["knockout_TARGET"]["gene"] == "ENSG_TEST"
    assert controls["knockout_TARGET"]["objective"] == pytest.approx(0)
    assert gene.name == original_name
    assert model.slim_optimize() == pytest.approx(10)
