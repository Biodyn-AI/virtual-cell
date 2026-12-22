"""Manufactured XML only: no captured source, initializer, rates or solver."""
from copy import deepcopy
from fractions import Fraction
import hashlib
import xml.etree.ElementTree as ET

import pytest

from vhcell.source_birth_structure_v2 import bind_birth_structure


def ci(name):
    node = ET.Element("ci"); node.text = name; return node


def cn(value):
    node = ET.Element("cn"); node.text = str(value); return node


def op(name, *children):
    node = ET.Element("apply"); ET.SubElement(node, name)
    node.extend(children); return node


def fixture(self_product=False):
    root = ET.Element("sbml")
    model = ET.SubElement(root, "model", timeUnits="second", volumeUnits="litre")
    volumes = ET.SubElement(model, "listOfCompartments")
    ET.SubElement(volumes, "compartment", id="Cytoplasm", size="2", units="litre", constant="true")
    ET.SubElement(volumes, "compartment", id="Nucleus", size="3", units="litre", constant="true")
    species = ET.SubElement(model, "listOfSpecies")
    parameters = ET.SubElement(model, "listOfParameters")
    reactions = ET.SubElement(model, "listOfReactions")
    owners = [(7, "A", "shared"), (2, "B", "shared"), (11, "C", "productC")]
    if self_product:
        owners[1] = (131, "EIF4E", "EIF4E")
    def state(name, compartment="Cytoplasm"):
        ET.SubElement(species, "species", id=name, compartment=compartment,
            initialConcentration="0.3", constant="false", boundaryCondition="false", hasOnlySubstanceUnits="false")
    for name in ["EIF4E", "shared", "productC", "unrelated"]: state(name)
    state("TF1", "Nucleus"); state("TF2", "Nucleus")
    def parameter(name, value):
        ET.SubElement(parameters, "parameter", id=name, value=str(value), constant="true")
    def reaction(name, reactants, products, expression, modifiers=()):
        node = ET.SubElement(reactions, "reaction", id=name, reversible="false")
        for field, names in [("listOfReactants", reactants), ("listOfProducts", products)]:
            if names:
                group = ET.SubElement(node, field)
                for symbol in names:
                    ET.SubElement(group, "speciesReference", species=symbol, stoichiometry="1", constant="true")
        if modifiers:
            group = ET.SubElement(node, "listOfModifiers")
            for symbol in modifiers: ET.SubElement(group, "modifierSpeciesReference", species=symbol)
        math = ET.SubElement(ET.SubElement(node, "kineticLaw"), "math"); math.append(expression)
        return node
    for index, gene, product in owners:
        a, inactive, rna = "ag_"+gene, "ig_"+gene, "m_"+gene
        for name in [a, inactive, rna]: state(name)
        for suffix, value in [("on", ".25"), ("off", ".75"), ("alpha", ".5"), ("beta", ".1"),
                              ("decay", ".2"), ("translation", ".3"), ("Km", "5"), ("K1", "2"), ("K2", "3"), ("n", "4")]:
            parameter(gene+suffix, value)
        def fourth(tf, k): return op("power", op("divide", ci(tf), ci(gene+k)), ci(gene+"n"))
        if gene == "A": factor = cn(0)
        elif gene in ("B", "EIF4E"):
            z = fourth("TF1", "K1"); factor = op("divide", deepcopy(z), op("plus", cn(1), deepcopy(z)))
        else:
            z1, z2 = fourth("TF1", "K1"), fourth("TF2", "K2")
            factor = op("divide", op("plus", deepcopy(z1), deepcopy(z2)),
                        op("plus", cn(1), deepcopy(z1), deepcopy(z2)))
        reaction("vGac"+str(index), [inactive], [a], op("times", ci(gene+"on"), ci(inactive)))
        reaction("vGin"+str(index), [a], [inactive], op("times", ci(gene+"off"), ci(a)))
        reaction("vTC"+str(index), [], [rna], op("times", op("plus", op("times", ci(gene+"alpha"), ci(a)),
            op("times", ci(gene+"beta"), ci(a), factor)), ci("Cytoplasm")))
        reaction("vTCd"+str(index), [rna], [], op("times", ci(gene+"decay"), ci(rna), ci("Cytoplasm")))
        reaction("vTL"+str(index), [], [product], op("times", ci(gene+"translation"), ci(rna),
            op("divide", ci("EIF4E"), op("plus", ci(gene+"Km"), ci("EIF4E"))), ci("Cytoplasm")),
            [rna] if product == "EIF4E" else [rna, "EIF4E"])
    # Unrelated repeated references are legal: selected ownership checks must
    # not reproduce a previous over-strict whole-source duplicate check.
    parameter("otherRate", "1")
    reaction("unrelatedReaction", ["unrelated", "unrelated"], ["shared"], ci("otherRate"))
    return root, owners


def find(root, kind, identifier):
    return next(node for node in root.iter(kind) if node.get("id") == identifier)


def law(root, name):
    return find(root, "reaction", name).find("kineticLaw/math")[0]


def bind(root, owners):
    payload = ET.tostring(root)
    return bind_birth_structure(payload, owners, hashlib.sha256(payload).hexdigest())


def test_three_narrow_families_and_noncontiguous_owner_order():
    root, owners = fixture(); report = bind(root, owners)
    assert report["passed"] is True
    assert report["schema"] == "source_birth_structure_v2"
    assert report["counts"] == {"owners": 3, "literal_zero_factor": 1, "single_hill4": 1, "or_hill4": 1}
    assert [(r["index"], r["gene"], r["product"]) for r in report["rows"]] == owners
    first, second, third = report["rows"]
    assert first["parameters"]["beta"] == {"id": "Abeta", "literal": ".1", "fraction": "1/10"}
    assert first["transcription"]["induced_term_upper_fraction"] == "0"
    assert second["transcription"]["induced_term_upper_fraction"] == "1/10"
    assert [t["TF"] for t in third["transcription"]["hill_terms"]] == ["TF1", "TF2"]
    assert first["volume"] == {"id": "Cytoplasm", "literal": "2", "fraction": "2"}
    assert first["parameters"]["kon"]["id"] == "Aon"
    assert report["coefficient_interpretation"] == "exact source decimal literals"
    assert report["ceilings_instantiated"] is False and report["actual_initializers_bound"] is False
    assert report["full_network_positivity_proved"] is False and report["physical_clock_calibrated"] is False
    assert first["product"] == second["product"]  # Shared stocks are permitted, not functionally assigned.
    assert set(first["ast_sha256"]) == {"Gac", "Gin", "TC", "RNA_decay", "TL"}
    assert all(len(checksum) == 64 for checksum in first["ast_sha256"].values())


def test_nonstationary_declared_promoter_values_are_not_actual_entry_anchors():
    root, owners = fixture()
    # All declared ag/ig are.3, whereas on/off=.25/.75. The structural
    # theorem permits arbitrary separately checked nonnegative entry anchors.
    assert bind(root, owners)["passed"] is True


def test_sha_is_checked_on_exact_bytes_before_parsing():
    root, owners = fixture(); payload = ET.tostring(root)
    with pytest.raises(ValueError): bind_birth_structure(payload, owners, "0"*64)
    with pytest.raises(TypeError): bind_birth_structure(payload.decode(), owners, hashlib.sha256(payload).hexdigest())


@pytest.mark.parametrize("mutation", ["negative_alpha", "negative_beta", "negative_kappa", "zero_decay", "zero_Km",
    "zero_HillK", "negative_HillK", "exponent3", "nonconstant", "zero_switches"])
def test_invalid_fixed_coefficients_and_domains_reject(mutation):
    root, owners = fixture()
    choices = {"negative_alpha": ("Balpha", "-1"), "negative_beta": ("Bbeta", "-1"),
        "negative_kappa": ("Btranslation", "-1"), "zero_decay": ("Bdecay", "0"),
        "zero_Km": ("BKm", "0"), "zero_HillK": ("BK1", "0"),
        "negative_HillK": ("BK1", "-1"), "exponent3": ("Bn", "3")}
    if mutation in choices:
        name, value = choices[mutation]; find(root, "parameter", name).set("value", value)
    elif mutation == "nonconstant": find(root, "parameter", "Balpha").set("constant", "false")
    else:
        for name in ("Bon", "Boff"): find(root, "parameter", name).set("value", "0")
    with pytest.raises(ValueError): bind(root, owners)


@pytest.mark.parametrize("mutation", ["extra_TF", "mismatched_Hill", "nested_denominator", "hidden_zero_singularity", "nonlinear_decay", "extra_volume"])
def test_unknown_rewrites_are_not_simplified_into_a_valid_template(mutation):
    root, owners = fixture(); tc = law(root, "vTC2"); factor = tc[1][2][3]
    if mutation == "extra_TF": factor.append(ci("TF2"))
    elif mutation == "mismatched_Hill": factor[2][2][1][1].text = "TF2"
    elif mutation == "nested_denominator":
        factor.remove(factor[2]); factor.append(op("divide", cn(1), cn(0)))
    elif mutation == "hidden_zero_singularity":
        induction = law(root, "vTC7")[1][2]; induction.remove(induction[3])
        induction.append(op("times", cn(0), op("divide", cn(1), cn(0))))
    elif mutation == "nonlinear_decay":
        decay = law(root, "vTCd2"); decay.remove(decay[2]); decay.insert(2, op("power", ci("m_B"), cn(2)))
    else: tc.append(ci("Cytoplasm"))
    with pytest.raises(ValueError): bind(root, owners)


@pytest.mark.parametrize("mutation", ["writer", "catalyst", "promoter_writer", "duplicate_selected_ref"])
def test_extra_selected_stoichiometric_participation_rejects(mutation):
    root, owners = fixture(); reaction = find(root, "reaction", "unrelatedReaction")
    if mutation == "duplicate_selected_ref": reaction = find(root, "reaction", "vTC2")
    products = reaction.find("listOfProducts")
    state = "ag_B" if mutation == "promoter_writer" else "m_B"
    ET.SubElement(products, "speciesReference", species=state, stoichiometry="1", constant="true")
    if mutation == "catalyst":
        ET.SubElement(reaction.find("listOfReactants"), "speciesReference", species=state, stoichiometry="1", constant="true")
    with pytest.raises(ValueError): bind(root, owners)


@pytest.mark.parametrize("mutation", ["shadow", "boundary", "amount", "compartment", "zero_volume", "changing_volume", "wrong_product", "missing_EIF_modifier", "unknown_symbol"])
def test_shadowing_extent_and_source_identity_guards(mutation):
    root, owners = fixture()
    if mutation == "shadow":
        local = ET.SubElement(find(root, "reaction", "vTC2").find("kineticLaw"), "listOfLocalParameters")
        ET.SubElement(local, "localParameter", id="Bbeta", value="1")
    elif mutation == "boundary": find(root, "species", "m_B").set("boundaryCondition", "true")
    elif mutation == "amount": find(root, "species", "m_B").set("hasOnlySubstanceUnits", "true")
    elif mutation == "compartment": find(root, "species", "m_B").set("compartment", "Nucleus")
    elif mutation == "zero_volume": find(root, "compartment", "Cytoplasm").set("size", "0")
    elif mutation == "changing_volume": find(root, "compartment", "Cytoplasm").set("constant", "false")
    elif mutation == "wrong_product": find(root, "reaction", "vTL2").find("listOfProducts/speciesReference").set("species", "unrelated")
    elif mutation == "missing_EIF_modifier":
        modifiers = find(root, "reaction", "vTL2").find("listOfModifiers"); modifiers.remove(modifiers[1])
    else: law(root, "vTC2")[1][1][1].text = "undeclared"
    with pytest.raises(ValueError): bind(root, owners)


@pytest.mark.parametrize("collection,child", [("listOfRules", "assignmentRule"), ("listOfEvents", "event"),
    ("listOfInitialAssignments", "initialAssignment"), ("listOfFunctionDefinitions", "functionDefinition")])
def test_hidden_assignments_or_function_semantics_reject(collection, child):
    root, owners = fixture(); ET.SubElement(ET.SubElement(root.find("model"), collection), child)
    with pytest.raises(ValueError): bind(root, owners)


def test_a_contradictory_passed_annotation_cannot_override_the_equations():
    root, owners = fixture(); ET.SubElement(ET.SubElement(root.find("model"), "annotation"), "proof", passed="true")
    find(root, "parameter", "Bn").set("value", "3")
    with pytest.raises(ValueError): bind(root, owners)


@pytest.mark.parametrize("owners", [[], [(True, "A", "shared")], [(0, "A", "shared")],
    [(7, "A", "shared"), (7, "B", "shared")], [(7, "A", "shared"), (2, "A", "shared")],
    [(7, "A", "")], [(99, "A", "shared")]])
def test_explicit_owner_indices_and_identity_must_be_unambiguous(owners):
    root, _ = fixture()
    with pytest.raises(ValueError): bind(root, owners)


def test_duplicate_symbol_ids_reject_even_if_unrelated_to_the_selected_owner():
    root, owners = fixture(); parameters = root.find("model/listOfParameters")
    parameters.append(deepcopy(parameters[0]))
    with pytest.raises(ValueError): bind(root, owners)


def test_numeric_literal_spelling_is_normalized_without_cancelling_expressions():
    root, owners = fixture()
    for node in root.iter("cn"):
        if node.text == "1": node.text = "1.0"
        if node.text == "0": node.text = "0.000"
    assert bind(root, owners)["counts"]["literal_zero_factor"] == 1


@pytest.mark.parametrize("literal", ["1/2", "1_000", "nan", "inf"])
def test_parameter_values_must_be_finite_decimal_literals(literal):
    root, owners = fixture(); find(root, "parameter", "Balpha").set("value", literal)
    with pytest.raises(ValueError): bind(root, owners)


def test_EIF4E_product_role_needs_only_own_RNA_as_modifier():
    root, owners = fixture(self_product=True)
    report = bind(root, owners)
    row = report["rows"][1]
    assert (row["index"], row["gene"], row["product"]) == (131, "EIF4E", "EIF4E")
    assert row["species"]["RNA"] == "m_EIF4E"
    assert row["transcription"]["family"] == "single_hill4"
    assert row["parameters"]["eif4e_Km"]["fraction"] == "5"
    modifiers = find(root, "reaction", "vTL131").find("listOfModifiers")
    assert [node.get("species") for node in modifiers] == ["m_EIF4E"]


@pytest.mark.parametrize("mutation", ["missing", "extra", "duplicate"])
def test_ordinary_TL_modifier_roles_remain_exact(mutation):
    root, owners = fixture()
    modifiers = find(root, "reaction", "vTL2").find("listOfModifiers")
    if mutation == "missing": modifiers.remove(modifiers[0])
    else:
        ET.SubElement(modifiers, "modifierSpeciesReference", species="TF1" if mutation == "extra" else "m_B")
    with pytest.raises(ValueError): bind(root, owners)


@pytest.mark.parametrize("mutation", ["missing_RNA", "duplicate_RNA", "extra_EIF4E", "wrong_product"])
def test_self_product_role_does_not_waive_other_guards(mutation):
    root, owners = fixture(self_product=True)
    reaction = find(root, "reaction", "vTL131"); modifiers = reaction.find("listOfModifiers")
    if mutation == "missing_RNA": modifiers.remove(modifiers[0])
    elif mutation == "duplicate_RNA": ET.SubElement(modifiers, "modifierSpeciesReference", species="m_EIF4E")
    elif mutation == "extra_EIF4E": ET.SubElement(modifiers, "modifierSpeciesReference", species="EIF4E")
    else: reaction.find("listOfProducts/speciesReference").set("species", "shared")
    with pytest.raises(ValueError): bind(root, owners)
