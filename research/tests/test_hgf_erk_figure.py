"""Both ERK bands must enter a within-lane background-corrected comparison."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_hgf_erk_figure import lane_signal, ligand_contrasts


def test_doublet_area_has_correct_background_when_brightness_drifts():
    image=np.repeat((100.+2*np.arange(16))[:,None],12,axis=1)
    image[6,4:8]-=10
    image[8,4:8]-=20
    record=lane_signal(image,6,2,(5,10),((1,4),(11,14)),'difference')
    assert record['integrated_signal']==pytest.approx(120)
    assert record['floor_fraction']==0


def test_paired_ratios_correct_for_total_lanes():
    rows={'EGF':{10:{'phospho':4.,'total':2.}},'HGF':{10:{'phospho':4.,'total':4.}}}
    assert ligand_contrasts(rows)=={10:-1.}
