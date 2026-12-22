import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_myc_proteoform_observation import ARMS, membership, temporal_ratios


def test_cleavage_ending_peptide_survives_and_site_spanning_peptide_does_not():
    sequence='MABPLVLKRCDFFR'
    assert membership(sequence,'ABPLVLK')['classification']=='N retained'
    assert membership(sequence,'VLKRC')['classification']=='spans cleavage'
    assert membership(sequence,'RCDFFR')['classification']=='C distal'
    assert membership(sequence,'ABPLVLK')['cleavage_lysine_1based']==8
    assert membership(sequence,'ABC') is None


def test_ambiguous_motif_and_nonspecific_peptides_are_rejected():
    with pytest.raises(ValueError):
        membership('PLVLKRCPLVLKRC','PLV')
    with pytest.raises(ValueError):
        membership('QQPLVLKRCQQ','QQ')


def test_longitudinal_reporter_ratios_preserve_vehicle_and_missing_channel():
    row={a+'_1hr':'2' for a in ('pbs',*ARMS)}
    row.update({a+'_24hr':'3' for a in ARMS},pbs_24hr='1',egf_tgf_24hr='NA')
    ratios=temporal_ratios(row)
    assert ratios['pbs_24over1']==.5
    assert ratios['egf_24over1']==1.5
    assert ratios['egf_tgf_24over1'] is None
