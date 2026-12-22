"""Manufactured tiny Cobra construction only; all optimization is forbidden."""

from copy import deepcopy

import cobra
from cobra.util.array import create_stoichiometric_matrix
import numpy as np
from optlang.glpk_interface import Model as GlpkModel
import pytest

from vhcell.biosynthesis import AA_BINDINGS, CURRENCIES, build_protein_task
from vhcell.operator_embedding import OperatorEmbedding
from vhcell.rna_biosynthesis import build_rna_task
from vhcell.task_assembly_v2 import assemble_reference_tasks as assemble_eighty
from vhcell.task_assembly_v3 import assemble_reference_tasks
from test_task_assembly_v2 import native_fixture, references, model_signature


@pytest.fixture(autouse=True)
def forbid_every_optimizer(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Only tiny model construction is authorized; no LP")
    monkeypatch.setattr(cobra.Model, "optimize", forbidden)
    monkeypatch.setattr(GlpkModel, "optimize", forbidden)


def naive(native, refs):
    audits = []
    for index, ref in enumerate(refs):
        label = ("CYTO80_" if index < 80 else "CYTO162_") + str(index)
        if ref["kind"] == "RNA":
            native, audit = build_rna_task(native, ref["counts"], label=label, compartment="n")
            audit = {"translation_reaction": audit["polymerization_reaction"], **audit}
        else:
            native, audit = build_protein_task(native, ref["counts"], label=label)
        audits.append({"event": ref["event"], **audit})
    return native, audits


@pytest.mark.parametrize("protein_first", [False, True])
def test_all162_mixed_tasks_match_naive_every_attribute_and_operator(protein_first):
    refs = references(162, protein_first=protein_first)
    untouched_refs = deepcopy(refs)
    expected, expected_audits = naive(native_fixture(), refs)
    native = native_fixture()
    actual, audits = assemble_reference_tasks(native, refs)
    assert actual is native
    assert model_signature(actual) == model_signature(expected)
    np.testing.assert_array_equal(create_stoichiometric_matrix(actual), create_stoichiometric_matrix(expected))
    assert audits == expected_audits and refs == untouched_refs
    assert [a["label"] for a in audits] == ["CYTO80_" + str(i) if i < 80 else "CYTO162_" + str(i) for i in range(162)]
    assert audits[0]["disabled_background"][0]["old_bounds"] == [.25, 5]
    assert audits[0]["disabled_background"][1]["old_bounds"] == [-2, 9]
    assert all(change["old_bounds"] == [0, 0] for audit in audits[1:] for change in audit["disabled_background"])


def test_old80_prefix_is_exact_even_when_appended_tasks_expand_template_currencies():
    refs = references(162)
    for ref in refs[:80]:
        if ref["kind"] == "protein": ref["counts"] = {"A": 2}
    old, old_audits = assemble_eighty(native_fixture(), refs[:80])
    new, new_audits = assemble_reference_tasks(native_fixture(), refs)
    old_signature, new_signature = model_signature(old), model_signature(new)
    assert new_audits[:80] == old_audits
    assert new_signature["metabolites"][:len(old.metabolites)] == old_signature["metabolites"]
    assert new_signature["reactions"][:len(old.reactions)] == old_signature["reactions"]
    assert new_signature["objective"] == old_signature["objective"]
    assert new_signature["notes"] == old_signature["notes"]
    old_matrix = create_stoichiometric_matrix(old, array_type="lil").tocsr()
    new_matrix = create_stoichiometric_matrix(new, array_type="lil").tocsr()
    old_matrix.sort_indices(); new_matrix.sort_indices()
    old_bounds = np.array([r.bounds for r in old.reactions])
    new_bounds = np.array([r.bounds for r in new.reactions])
    embedding = OperatorEmbedding(old_matrix, old_bounds, [m.id for m in old.metabolites], [r.id for r in old.reactions],
        new_matrix, new_bounds, [m.id for m in new.metabolites], [r.id for r in new.reactions])
    assert new_matrix.shape == (old_matrix.shape[0] + 82, old_matrix.shape[1] + 164)
    assert embedding.column_indices == tuple(range(len(old.reactions)))
    assert embedding.row_indices == tuple(range(len(old.metabolites)))
    flux = np.arange(len(old.reactions), dtype=float) / 100
    lifted = embedding.lift(flux)
    assert embedding.verify_lift(flux, lifted)
    np.testing.assert_array_equal(lifted[:len(flux)], flux)
    assert np.all(lifted[len(flux):] == 0)
    assert all(tuple(new.reactions[i].bounds) == (0, 1000) for i in embedding.new_column_indices)


def test_same_owned_native_no_copy_and_fixed_nongrowing_template(monkeypatch):
    native = native_fixture()
    original_copy, sizes = cobra.Model.copy, []
    def checked_copy(model):
        assert model is not native
        assert not any(m.id.startswith("VHC_") for m in model.metabolites)
        assert [r.id for r in model.reactions] == ["MAR13082", "MAR10062"]
        sizes.append((len(model.metabolites), len(model.reactions)))
        return original_copy(model)
    monkeypatch.setattr(cobra.Model, "copy", checked_copy)
    actual, _ = assemble_reference_tasks(native, references(162))
    assert actual is native and len(sizes) == 162 and len(set(sizes)) == 1


@pytest.mark.parametrize("kind", ["old_token", "new_token", "new_task", "new_drain"])
def test_late_identifier_collisions_reject_before_native_mutation(kind):
    native = native_fixture()
    if kind == "old_token": native.add_metabolites([cobra.Metabolite("VHC_CYTO80_78_RNA5PPP_n")])
    elif kind == "new_token": native.add_metabolites([cobra.Metabolite("VHC_CYTO162_160_RNA5PPP_n")])
    else: native.add_reactions([cobra.Reaction("VHC_CYTO162_161_" + ("translation" if kind == "new_task" else "delivery"))])
    before = model_signature(native)
    matrix = create_stoichiometric_matrix(native)
    with pytest.raises(ValueError): assemble_reference_tasks(native, references(162))
    assert model_signature(native) == before
    np.testing.assert_array_equal(create_stoichiometric_matrix(native), matrix)


@pytest.mark.parametrize("corruption", ["missing_background", "RNA_charge", "protein_charge", "AA_name", "missing_tRNA", "late_counts"])
def test_defensive_body_checks_leave_owned_native_unchanged(corruption):
    native, refs = native_fixture(), references(162)
    if corruption == "missing_background": native.remove_reactions(["MAR10062"])
    elif corruption == "RNA_charge": native.metabolites.get_by_id("MAM01371n").charge = -3
    elif corruption == "protein_charge": native.metabolites.get_by_id(CURRENCIES["GTP"][0]).charge = None
    elif corruption == "AA_name": native.metabolites.get_by_id(AA_BINDINGS["A"][0]).name = "not alanine"
    elif corruption == "missing_tRNA": native.remove_metabolites([native.metabolites.get_by_id(AA_BINDINGS["K"][2])])
    else: refs[-1]["counts"] = {"A": True}
    before = model_signature(native)
    with pytest.raises(ValueError): assemble_reference_tasks(native, refs)
    assert model_signature(native) == before


def test_empty_oversize_and_duplicate_events_do_not_mutate_native():
    native = native_fixture()
    before = model_signature(native)
    actual, audits = assemble_reference_tasks(native, [])
    assert actual is native and audits == []
    with pytest.raises(ValueError): assemble_reference_tasks(native, references(163))
    refs = references(162)
    refs[-1]["event"] = refs[0]["event"]
    with pytest.raises(ValueError): assemble_reference_tasks(native, refs)
    assert model_signature(native) == before


def test_appended_objects_belong_to_native_and_keep_no_template_model_references():
    native, audits = assemble_reference_tasks(native_fixture(), references(82))
    for audit in audits[80:]:
        for name in (audit["translation_reaction"], audit["delivery_reaction"]):
            reaction = native.reactions.get_by_id(name)
            assert reaction.model is native and all(m.model is native for m in reaction.metabolites)
    assert native.metabolites.get_by_id("native_only").annotation == {"fixture": "native annotation"}
