from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_first_bracket_preserves_explicit_failure_when_sos_cannot_restore_rppa():
    from forecast_egf_sos_transfer import bounded_factor
    fitted,attained=bounded_factor(lambda f: .4+f/10,1.01,[1.,2.,4.,8.,16.])
    assert attained and fitted==pytest.approx(6.1)
    assert bounded_factor(lambda f:1.-.5/f,1.4,[1.,2.,4.,8.])==(8.,False)


def test_paired_internal_and_surface_sos_ledger_uses_receptor_occupancy_and_product_identity():
    import libsbml
    from forecast_egf_sos_transfer import exchange_ledger
    path=Path('/dev/shm/vhcell-ancestral-expression/pol2-transient.xml')
    if not path.is_file():
        pytest.skip('Staged complete model required for native receptor ledger')
    doc=libsbml.readSBMLFromFile(str(path))
    rates=exchange_ledger(doc.getModel())
    assert len(rates)==16
    assert {r['rate'] for k,r in rates.items() if k.startswith('vRP21_')}=={1.}
    assert {r['rate'] for k,r in rates.items() if k.startswith('vRP24_')}=={10.}


def test_turnover_ceiling_on_a_captured_substrate_includes_dissociation_and_degradation():
    from review_egf_sos_encounter_limits import capture_probabilities

    p = capture_probabilities(10., 10., .01, 64.)
    assert p['native_product_probability'] == pytest.approx(10 / 20.01)
    assert p['scaled_product_probability'] == pytest.approx(640 / 650.01)
    assert p['upper_conversion_gain_per_capture'] == pytest.approx(2.001)
