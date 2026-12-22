from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from simulate_mcf10a_hgf import concentrations


def test_effective_input_uses_same_mass_units_and_keeps_vehicle_exactly_zero():
    nominal=concentrations([0,40],'nominal')
    fitted=concentrations([0,40],'calibrated')
    assert nominal==pytest.approx([0.,40/79.7])
    assert fitted==pytest.approx([0.,40/79.7*.0032811492927130974])
    with pytest.raises(ValueError):
        concentrations([1,1],'calibrated')


def test_met_plc_keeps_nominal_dose_and_reconstructs_the_frozen_funded_cell():
    from hashlib import sha256
    from fit_erk_rna_response import background
    from simulate_mcf10a_hgf import hgf_model, finite

    base=background()
    xml,evidence=hgf_model(base,'flat90-pol2','met-plc')
    assert concentrations([0,40],'met-plc')==concentrations([0,40],'nominal')
    assert sha256(xml.encode()).hexdigest()=='3535284a23ecb4dda8324c761806bb43a9515118b923244b9e2f6f3f32d1e200'
    assert evidence['sbml_sha256']=='84f4dbff7108e536a7533016a9db8369a673fc3b218a394f72f9fb915a1ed216'
    ledger,_=finite.load_reference_ledger()
    laws,_,lengths,_=finite.funding_inputs(xml,ledger,reference_sbml=base,expanded=True)
    assert len(laws)==9 and laws.keys()==lengths.keys()


def test_met_plc_rejects_rasgrp3_fit_under_a_different_signaling_background():
    from simulate_mcf10a_hgf import simulate

    with pytest.raises(ValueError,match='flat90-pol2'):
        simulate([40.],[0,60],'met-plc','standard',None,'flat90-rasgrp3-hgf')
