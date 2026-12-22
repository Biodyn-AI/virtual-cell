"""The same-plex histone reference weights families equally and rejects ambiguous sequences."""
from pathlib import Path
import sys

import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_myc_histone_observation import reference_fold, matching_family


def test_shared_with_variant_or_decoy_is_ineligible():
    proteins = [('H2A','KPEPTLDER'),('H2A','PEPTIDERK'),(None,'PEPTLDERAA')]
    assert matching_family('PEPTLDER', proteins) is None
    assert matching_family('PEPTIDER', proteins[:2]) == 'H2A'
    assert matching_family('AAAA', proteins) is None


def test_break_even_scales_myc_by_dna_per_cell_and_deduplicates_sequences():
    from math import log2
    families = {'H2A':{'A':[0.,0.], 'B':[0.]}, 'H4':{'C':[log2(4.)]}}
    summary = reference_fold(families, 0.8)
    assert summary['histone_fold'] == pytest.approx(2.)
    assert summary['MYC_over_histone_fold'] == pytest.approx(0.4)
    assert summary['equal_MYC_per_cell_DNA_fold'] == pytest.approx(2.5)
    assert summary['omit_one_family_MYC_over_histone_range'] == pytest.approx([0.2,0.8])


def test_single_family_is_insufficient_for_aggregate():
    assert reference_fold({'H4':{'P':[0.]}}, 0.8)['MYC_over_histone_fold'] is None


def test_combo_channel_requires_quantified_positive_reporter_pair():
    from review_myc_conditional_histones import reporter_log_ratio
    row={"egf_tgf_24hr":"4","egf_24hr":"2","pbs_24hr":"NA","tgf_24hr":"0"}
    assert reporter_log_ratio(row,"egf_tgf","egf",24)==1
    assert reporter_log_ratio(row,"egf_tgf","pbs",24) is None
    assert reporter_log_ratio(row,"tgf","egf",24) is None


def test_two_gate_dna_proxy_increases_in_a_mixture_with_more_upper_peak_cells():
    from review_myc_dna_proxy import two_gate_ratio
    assert two_gate_ratio(.5, .25, 2.) == pytest.approx(1.2)
    assert two_gate_ratio(.5, .25, 1.) == 1
    with pytest.raises(ValueError):
        two_gate_ratio(1.25, .25, 2.)
