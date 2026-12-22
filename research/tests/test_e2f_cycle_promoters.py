from pathlib import Path
import sys

import libsbml
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from fit_erk_rna_response import background
from vhcell.e2f_cycle_promoters import TARGETS, DRIVER, GAIN, apply_cycle_gain


def test_only_four_native_births_change_and_driver_starts_uninduced():
    source = background()
    parent = libsbml.readSBMLFromString(source)
    variant = libsbml.readSBMLFromString(apply_cycle_gain(source, 16))
    before, after = parent.getModel(), variant.getModel()
    changed = {r.getId() for r in before.getListOfReactions()
               if libsbml.formulaToL3String(r.getKineticLaw().getMath())
               != libsbml.formulaToL3String(after.getReaction(r.getId()).getKineticLaw().getMath())}
    assert changed == {'vTC13', 'vTC16', 'vTC19', 'vTC27'}
    assert set(TARGETS) == {'CDC25A','CCNA2','CCNE1','CDK1'}
    for gene, reaction in TARGETS.items():
        birth = after.getReaction(reaction)
        assert birth.getProduct(0).getSpecies() == 'm_' + gene
        assert DRIVER in [m.getSpecies() for m in birth.getListOfModifiers()]
        formula = libsbml.formulaToL3String(birth.getKineticLaw().getMath())
        assert GAIN + ' * ' + DRIVER in formula
    assert after.getNumSpecies() == before.getNumSpecies() + 1
    assert after.getNumReactions() == before.getNumReactions() + 2
    assert after.getParameter(GAIN).getValue() == 16
    assert after.getParameter('cycle_response_seconds').getValue() == 28800
    assert after.getSpecies(DRIVER).getInitialConcentration() == 0
    assert 'dusp6_inducible_activity' in libsbml.formulaToL3String(
        after.getReaction('cycle_response_birth').getKineticLaw().getMath())
    assert DRIVER in libsbml.formulaToL3String(after.getReaction('cycle_response_loss').getKineticLaw().getMath())


def test_locked_background_and_nonnegative_gain():
    with pytest.raises(ValueError, match='background'):
        apply_cycle_gain('changed source', 4)
    with pytest.raises(ValueError, match='gain'):
        apply_cycle_gain(background(), -1)


def test_three_stage_variant_keeps_original_forecast_and_uses_only_last_stage_for_births():
    from hashlib import sha256
    source = background()
    assert sha256(apply_cycle_gain(source,16).encode()).hexdigest() == 'e88c0c0a2ed8ff620e4af4c307f28404853c281de1847da93a71e3a00edde86d'
    document = libsbml.readSBMLFromString(apply_cycle_gain(source,16,stages=3))
    model = document.getModel()
    for identifier, driver, state in [('cycle_stage1','dusp6_inducible_activity','cycle_growth_stage1'),
                                      ('cycle_stage2','cycle_growth_stage1','cycle_growth_stage2'),
                                      ('cycle_response','cycle_growth_stage2',DRIVER)]:
        birth = model.getReaction(identifier+'_birth')
        loss = model.getReaction(identifier+'_loss')
        assert birth.getProduct(0).getSpecies() == state
        assert birth.getModifier(0).getSpecies() == driver
        assert loss.getReactant(0).getSpecies() == state
        assert model.getSpecies(state).getInitialConcentration() == 0
    for identifier in TARGETS.values():
        formula = libsbml.formulaToL3String(model.getReaction(identifier).getKineticLaw().getMath())
        assert DRIVER in formula and 'cycle_growth_stage' not in formula
    with pytest.raises(ValueError):
        apply_cycle_gain(source,16,stages=2)
