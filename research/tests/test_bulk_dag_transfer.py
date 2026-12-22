from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_bulk_offset_is_identical_for_both_arms_and_uses_the_donor_per_cell_unit():
    from forecast_bulk_dag_transfer import offsets, log_contrasts
    bounds = offsets(80, 20)
    assert bounds['bulk_mean'] == pytest.approx(8e-8, abs=1e-20)
    assert bounds['bulk_minus_sem'] == pytest.approx(6e-8, abs=1e-20)
    assert bounds['bulk_plus_sem'] == pytest.approx(1e-7, abs=1e-20)
    assert log_contrasts([3., 7.], [1., 3.], 1.) == pytest.approx([1., 1.])
    with pytest.raises(ValueError, match='denominator'):
        log_contrasts([1.], [0.], 0.)


def test_independent_omissions_preserve_unpaired_baseline_denominator():
    from score_bulk_dag_transfer import summarize_assay
    s = summarize_assay([[1, 2, 3, 4], [2, 4, 6, 8], [4, 8, 12, 16]])
    assert s['log2_fold'] == pytest.approx([1, 2])
    assert s['omit_one_bounds'][0][0] < 1 < s['omit_one_bounds'][0][1]
    assert s['omit_one_bounds'][1][0] < 2 < s['omit_one_bounds'][1][1]
    assert s['omission_count'] == 64


def test_clearance_update_restricts_a_verified_native_dag_sink():
    import libsbml
    from forecast_dag_free_clearance import apply_dag_clearance
    doc = libsbml.SBMLDocument(3, 2)
    model = doc.createModel()
    model.setTimeUnits('second')
    parameter = model.createParameter()
    parameter.setId('k2359')
    parameter.setValue(.0108)
    reaction = model.createReaction()
    reaction.setId('vPd9')
    loss = reaction.createReactant()
    loss.setSpecies('DAG')
    loss.setStoichiometry(1.)
    reaction.createKineticLaw().setMath(libsbml.parseL3Formula('k2359 * DAG * Cytoplasm'))
    apply_dag_clearance(model, .0112)
    assert model.getParameter('k2359').getValue() == pytest.approx(.0112)
    with pytest.raises(ValueError, match='source'):
        apply_dag_clearance(model, .0141)


def test_source_normalization_is_identified_by_recovery_of_published_contrasts():
    from audit_dag_lipid_normalization import publication_errors
    # A second normalization can alter an already normalized lipid.
    groups = [[1, 1, 1, 1], [2, 2, 2, 2]]
    scaling = [[2, 2, 2, 2], [4, 4, 4, 4]]
    raw, reclosed = publication_errors(groups, scaling, [1.])
    assert raw == [0.]
    assert reclosed == [1.]


def test_deposited_donors_reconstruct_saved_amounts_when_staged():
    from forecast_bulk_dag_transfer import DONOR_NAME, donor_evidence, scenario_path
    from score_bulk_dag_transfer import RAW_INPUT, basal_catalog
    from score_flat90_transfer import RESULTS, read_json
    root = Path('/dev/shm/vhcell-dag-basal')
    if not (root / DONOR_NAME).is_file() or not (root / RAW_INPUT).is_file():
        pytest.skip('Integrates against authenticated original workbooks staged on the research server')
    assert donor_evidence(root / DONOR_NAME) == read_json(scenario_path(18))['donor']
    assert basal_catalog(root / RAW_INPUT) == read_json(RESULTS / 'bulk_dag_lipid_transfer_score.json.gz')['catalog']
