import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_feng_myc_phosphosites import verified_sites,drug_contrast


def test_two_modifications_keep_their_canonical_coordinates():
    sequences={'MYC':'XXKFELLPTPPLSPSRRYY','other':'ACDEF'}
    assert verified_sites('K.KFELLPT*PPLS*PSRR.S','MYC','T9tS13s',sequences)==('T9','S13')
    with pytest.raises(ValueError):
        verified_sites('K.KFELLPT*PPLS*PSRR.S','MYC','T9tS11s',sequences)


def test_drug_contrast_separates_constitutive_and_egf_effect():
    values={'DMSO_R1':6.,'DMSO+EGF_R1':9.,'drug_R1':4.,'drug+EGF_R1':6.}
    assert drug_contrast(values,'drug','R1')==dict(with_EGF=-3.,without_EGF=-2.,interaction=-1.)
    values['drug_R1']=None
    assert drug_contrast(values,'drug','R1')==dict(with_EGF=-3.,without_EGF=None,interaction=None)
