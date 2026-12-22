import numpy as np
import pytest

from vhcell.erk_rna_response import fit_gain, transcription_map


def test_fit_one_gain_restores_simulated_trace_and_enforces_flux_bounds():
    base = np.array([1., 1., 1.])
    unit = np.array([0.1, 0.4, 0.8])
    assert fit_gain(base, unit, base+2*unit, 0.) == pytest.approx(2., abs=1e-6)
    assert fit_gain(base, unit, np.array([.01, .01, .01]), 0.) == -1.
    assert 0 < fit_gain(base, unit, base+2*unit, 1.) < 2


def test_map_requires_existing_birth_and_correct_compartment_loss():
    from xml.etree.ElementTree import fromstring
    xml = fromstring('<model><species id="m_X" compartment="N"/><compartment id="N" size="2"/>'
        '<parameter id="k" value="0.25"/><reaction id="vTC4"><listOfProducts><speciesReference species="m_X" stoichiometry="1"/>'
        '</listOfProducts></reaction><reaction id="vTCd4"><listOfReactants><speciesReference species="m_X" stoichiometry="1"/>'
        '</listOfReactants><kineticLaw><math><apply><times/><ci>k</ci><ci>m_X</ci><ci>N</ci></apply></math></kineticLaw></reaction></model>')
    assert transcription_map(xml,['X']) == {'X':('vTC4',2.,.25)}
    xml.find('.//ci[.="N"]').text = 'wrong'
    with pytest.raises(ValueError):
        transcription_map(xml,['X'])
