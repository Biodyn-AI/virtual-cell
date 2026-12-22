"""Bounded MYC promoter sensitivity must preserve native resting transcription."""
from pathlib import Path

import pytest

from vhcell.myc_transcription import apply_myc_gain_sbml, anchored_rates

SOURCE = Path(__file__).resolve().parents[1] / 'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'


def test_anchored_rates_preserve_rest_and_scale_stimulus():
    occupancy = (35.5 / 250) ** 4 / (1 + (35.5 / 250) ** 4)
    for fraction in (0., 0.03, 1.):
        basal, inducible = anchored_rates(fraction)
        assert basal + occupancy * inducible == pytest.approx(0.001724363 + occupancy * .1)
        assert inducible == pytest.approx(fraction * .1)
        assert basal > 0
    assert anchored_rates(1.) == (.001724363, .1)


@pytest.mark.parametrize('invalid', [True, float('nan'), float('inf'), -.01, 1.01])
def test_invalid_fraction_fails(invalid):
    with pytest.raises(ValueError):
        anchored_rates(invalid)


def test_source_surgical_edit_and_fail_closed():
    libsbml = pytest.importorskip('libsbml')
    if not SOURCE.is_file():
        pytest.skip('Pinned SPARCED source lives on the compute server')
    source = SOURCE.read_text()
    assert apply_myc_gain_sbml(source, 1.) == source
    revised = apply_myc_gain_sbml(source, .03)
    documents = [libsbml.readSBMLFromString(text) for text in (source, revised)]
    before, after = [doc.getModel() for doc in documents]
    assert {p.getId() for p in before.getListOfParameters()
            if p.getValue() != after.getParameter(p.getId()).getValue()} == {'k2820_1', 'k2820_2'}
    assert before.getNumSpecies() == after.getNumSpecies()
    for reaction in before.getListOfReactions():
        lhs, rhs = reaction.getKineticLaw(), after.getReaction(reaction.getId()).getKineticLaw()
        assert libsbml.formulaToL3String(lhs.getMath()) == libsbml.formulaToL3String(rhs.getMath())
    with pytest.raises(ValueError):
        apply_myc_gain_sbml(revised, .03)


def test_full_fit_retains_boundaries_and_can_exclude_one_training_time():
    import sys
    import numpy as np
    sys.path.insert(0, str(SOURCE.parents[3] / 'scripts'))
    from fit_myc_transcription_gain import fit_gain

    def predicted(fraction):
        return np.array([1., 1. + fraction, 1. + 3. * fraction])
    for fraction in (0., .034, 1.):
        assert fit_gain(predicted, predicted(fraction), [1, 2]) == pytest.approx(fraction, abs=2e-6)
    target = np.array([1., 1.2, 99.])
    assert fit_gain(predicted, target, [1]) == pytest.approx(.2, abs=2e-6)
