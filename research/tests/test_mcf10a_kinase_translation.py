from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from simulate_mcf10a_kinase_response import exposure_inputs


def test_measured_dose_and_explicit_kinase_residual_use_separate_input_units():
    assert exposure_inputs('palbociclib',[.37,1.11,3.33])==pytest.approx([.37,1.,1.])
    assert exposure_inputs('MEK',[.1,.5])==[.1,.5]
    with pytest.raises(ValueError):
        exposure_inputs('MEK',[1.11])
    for invalid in ([],[-1.],[float('nan')],[.1,.1]):
        with pytest.raises(ValueError):
            exposure_inputs('palbociclib',invalid)


def test_calibrated_mutations_preserve_every_funded_translation_reaction():
    from forecast_myc_erk_synthesis import edit
    from forecast_palbo_synthesis_transfer import build
    from score_flat90_transfer import RESULTS,read_json
    from simulate_mcf10a_kinase_response import MYC,PALBO,background,finite,build_research_profile
    reference=background()
    parent,_=build_research_profile(reference,'flat90-pol2',RESULTS)
    ledger,_=finite.load_reference_ledger()
    expected=finite.funding_inputs(parent,ledger,reference_sbml=reference,expanded=True)[0]
    for strength,fit in read_json(MYC)['variants'].items():
        xml=edit(parent,fit['pivot_nM'],fit['weight'])
        assert finite.funding_inputs(xml,ledger,reference_sbml=reference,expanded=True)[0]==expected
    for strength in read_json(PALBO)['numerics']:
        xml,_=build(parent,strength)
        assert finite.funding_inputs(xml,ledger,reference_sbml=reference,expanded=True)[0]==expected
    with pytest.raises(ValueError):
        finite.funding_inputs(edit(parent,5.,.75),ledger,reference_sbml=reference,expanded=True)


def test_mk2206_uses_measured_effective_exposure_and_authentic_cdkn1b_promoter():
    from forecast_cdkn1b_akt import DRUG_FIT, GENE_FIT
    from score_flat90_transfer import read_json, RESULTS
    from simulate_mcf10a_kinase_response import background, build_research_profile, exposure_inputs, finite, mk2206_profile
    effective = read_json(DRUG_FIT)['estimates']['released']['accessible_nM']
    assert exposure_inputs('MK-2206',[0.,1.,10.]) == pytest.approx([0.,effective/10.,effective])
    for doses in ([-1.], [1.,1.]):
        with pytest.raises(ValueError):
            exposure_inputs('MK-2206',doses)
    reference = background()
    parent, _ = build_research_profile(reference,'flat90-pol2',RESULTS)
    ledger, _ = finite.load_reference_ledger()
    native, native_sha = mk2206_profile(parent,'native')
    candidate, candidate_sha = mk2206_profile(parent,'foxo-cdkn1b')
    assert native == parent and native_sha == read_json(GENE_FIT)['parent_sha256']
    assert candidate_sha == read_json(GENE_FIT)['candidate_sha256']
    assert finite.funding_inputs(candidate,ledger,reference_sbml=reference,expanded=True)[0] == finite.funding_inputs(
        native,ledger,reference_sbml=reference,expanded=True)[0]
