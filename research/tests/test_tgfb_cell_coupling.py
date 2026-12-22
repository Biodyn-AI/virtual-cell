from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from simulate_mcf10a_tgfb_response import signal_profile, transcription_model


def test_shared_driver_uses_exact_zero_and_dose_specific_signal():
    donor = {"ratios": {"0.0": [1., 1., 1.], "200.0": [1., 2., 4.]},
             "donor_max_excess": 2., "step_minutes": 1.}
    assert np.array_equal(signal_profile(donor, 200., 0), [0., .5, 1.])
    assert np.array_equal(signal_profile(donor, 0., 480.), [0., 0., 0.])
    with pytest.raises(ValueError):
        signal_profile(donor, 3., 0)


def test_published_gene_roster_edits_native_birth_laws_and_preserves_loss():
    import libsbml
    from fit_erk_rna_response import background
    from score_flat90_transfer import RESULTS, read_json
    from score_tgfb_smad_rna import SEALED
    from vhcell.rna_regulation_profiles import build_research_profile
    parent, _ = build_research_profile(background(), "flat90-pol2", RESULTS)
    xml, births = transcription_model(parent, read_json(SEALED)["genes"])
    donor = libsbml.readSBMLFromString(parent)
    cell = libsbml.readSBMLFromString(xml)
    assert len(births) > 65
    assert cell.getModel().getParameter("effective_nuclear_SMAD_input").getValue() == 0
    for rxn in births.values():
        assert "effective_nuclear_SMAD_input" in libsbml.formulaToL3String(cell.getModel().getReaction(rxn).getKineticLaw().getMath())
        loss = rxn.replace("vTC", "vTCd", 1)
        assert libsbml.formulaToL3String(donor.getModel().getReaction(loss).getKineticLaw().getMath()) == libsbml.formulaToL3String(cell.getModel().getReaction(loss).getKineticLaw().getMath())


def test_18h_withdrawal_pairs_every_smad_dose_with_single_egf_and_vehicle():
    from simulate_mcf10a_tgfb_response import experiment_arms
    assert experiment_arms([500., 400.], True) == [
        ("EGF_0_TGFB_0", 0., 0.), ("EGF_0_TGFB_500", 0., 500.),
        ("EGF_0_TGFB_400", 0., 400.), ("EGF_1.56_TGFB_0", 1.56, 0.),
        ("EGF_1.56_TGFB_500", 1.56, 500.), ("EGF_1.56_TGFB_400", 1.56, 400.)]
    assert experiment_arms([200.], False) == [("0.0", 0., 0.), ("200.0", 0., 200.)]


def test_funding_can_use_the_bounded_jacobian_without_changing_existing_callers(monkeypatch):
    import simulate_mcf10a_gefitinib as runner

    class SolverStarted(Exception):
        pass

    settings = []
    def capture(*args, **kwargs):
        settings.append(kwargs.get("bounded_numeric_jacobian", False))
        raise SolverStarted

    monkeypatch.setattr(runner.finite, "funding_simulation", capture)
    for options in ({}, {"bounded_numeric_jacobian": True}):
        with pytest.raises(SolverStarted):
            runner.funded(None, [], {}, {}, [], "tight", [0, 1440], **options)
    assert settings == [False, True]
