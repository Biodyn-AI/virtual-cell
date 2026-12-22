from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fit_erk_rna_response import background
from simulate_mcf10a_gefitinib import finite
from score_flat90_transfer import RESULTS
from vhcell.rna_regulation_profiles import build_research_profile


def test_rasgrp3_profile_rebuilds_signed_cell_and_preserves_nine_native_translation_reactions():
    base=background()
    xml,evidence=build_research_profile(base,'flat90-rasgrp3-hgf',RESULTS)
    assert evidence['sbml_sha256']=='bfef1bf93c7f33a6eabc143d45e3a688bfe40d48eb7ee5cfe0dc3e20f467d5e8'
    assert evidence['rasgrp3_training_series']=='GSE52096'
    ledger,_=finite.load_reference_ledger()
    laws,_,lengths,_=finite.funding_inputs(xml,ledger,reference_sbml=base,expanded=True)
    assert len(laws)==9 and laws.keys()==lengths.keys()
