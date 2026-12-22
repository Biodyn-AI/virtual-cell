from pathlib import Path
import sys

import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))

from fit_erk_rna_response import background
from simulate_mcf10a_kinase_response import mek_profile,finite
from vhcell.rna_regulation_profiles import build_research_profile
from score_flat90_transfer import RESULTS


def test_signed_adaptive_profile_preserves_all_nine_verified_birth_laws():
    base=background()
    parent,_=build_research_profile(base,'flat90-pol2',RESULTS)
    xml,digest=mek_profile(parent,'adaptive')
    assert digest=='a57faaca86899d4749aa25765e98e6acd88cdc1a0bf5bd4ce254ae93d8bb1cb4'
    assert 'myc_erk_response_memory' in xml
    ledger,_=finite.load_reference_ledger()
    laws,_,lengths,_=finite.funding_inputs(xml,ledger,reference_sbml=base,expanded=True)
    assert set(laws)==set(lengths) and len(laws)==9
    with pytest.raises(ValueError):
        mek_profile(parent,'shrunk')
