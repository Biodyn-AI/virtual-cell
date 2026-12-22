from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_promoter_occupancy_keeps_endpoints_and_remains_bounded():
    from forecast_tgfb_transcription_occupancy import occupancy
    signal=np.array([0.,.1,.5,1.])
    assert occupancy(signal,None) == pytest.approx(signal)
    assert occupancy(signal,.1) == pytest.approx([0.,.55,11/12,1.])
    with pytest.raises(ValueError):
        occupancy(np.array([0.,1.2]),.1)


def test_gain_fit_replays_the_repression_grid_and_prefers_the_smallest_absolute_tie():
    from forecast_tgfb_transcription_occupancy import fit_gain
    basis=np.array([0.,.1,.5,1.])
    gain,loss=fit_gain(basis,np.log2(1-.37*basis),True)
    assert gain==-.37 and loss<1e-12
    gain,loss=fit_gain(np.zeros(4),np.zeros(4),False)
    assert gain==0. and loss==0.


def test_panel_scores_paired_mean_and_three_individual_cultures():
    from score_tgfb_transcription_occupancy import summarize_panel
    rows={"A":{"paired_log2":[-1.,2.,2.],"prediction":{"constant":0.,"shared_occupancy":1.}},
          "B":{"paired_log2":[4.,1.,1.],"prediction":{"constant":0.,"shared_occupancy":1.}}}
    panel=summarize_panel(rows,["A","B"])
    assert panel["mae"]["shared_occupancy"] == pytest.approx(.5)
    assert panel["mae"]["constant"] == pytest.approx(1.5)
    assert panel["replicate_mae"]["shared_occupancy"] == pytest.approx([2.5,.5,.5])
    assert panel["gains_above_005"] == ["A","B"]


def test_sustained_production_uses_the_weakest_of_five_individual_cultures():
    from forecast_tgfb_sustained_rna import conservative_gain, step_fraction
    times=np.array([720.,720.,720.,1440.,1440.])
    fraction=step_fraction(times,180.)
    observations=np.log2(1+np.array([-.5,-.4,-.7,-.2,-.3])*fraction)
    assert conservative_gain(observations,times,180.) == pytest.approx(-.2)
    observations[2]=.1
    assert conservative_gain(observations,times,180.)==0
    assert conservative_gain(np.full(5,4.),times,180.)==3.


def test_detection_counts_umi_positive_cells_and_uses_physical_library_total():
    from review_tgfb_unresolved_abundance import cell_support
    assert cell_support([0, 1, 3, 0], 20000) == {
        "cells": 4, "detected_cells": 2, "at_least_two_UMI": 1, "UMI": 4, "per_10000_UMI": 2.}


def test_pairwise_pseudobulk_uses_mean_size_and_physical_zero_prior():
    from score_tgfb_six_day_single_cell import pairwise_log
    assert pairwise_log(np.array([10., 20.]), np.array([1000., 2000.])) == pytest.approx(0.)
    assert pairwise_log(np.array([0., 1.]), np.array([100., 100.])) == pytest.approx(np.log2(3.))


def test_author_cell_identifiers_have_distinct_clock_schedules():
    from review_tgfb_boston_author_qc import geo_barcode
    assert geo_barcode("V29_T5")==("V29_T4",4)
    assert geo_barcode("V23_T0")==("V23_T0",0)
    assert geo_barcode("V23_T8") is None


def test_fixed_phase_mix_can_remove_composition_only_change():
    from review_tgfb_boston_phase_composition import phase_contrasts
    counts=np.array([[[20,80],[40,40]]])
    libraries=np.array([[100,100],[200,50]])
    marginal, adjusted, within=phase_contrasts(counts,libraries,np.array([.2,.8]))
    assert marginal[0] < -.5
    assert adjusted[0] == pytest.approx(0.)
    assert within.ravel() == pytest.approx([0.,0.])
