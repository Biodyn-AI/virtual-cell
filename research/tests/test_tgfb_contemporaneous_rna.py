from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_split_vehicle_identity_requires_both_halves_and_recovers_reverse_order():
    from score_tgfb_contemporaneous_rna import vehicle_agreement
    ids=np.arange(1100)
    signal=np.sin(ids/28.)
    report=vehicle_agreement(ids,signal,-signal)
    assert report["day2_vehicle"]=="Vehicle2"
    changed=signal.copy()
    changed[ids%2==0]*=-1
    assert vehicle_agreement(ids,signal,changed)["day2_vehicle"] is None
    assert vehicle_agreement(ids[:200],signal[:200],-signal[:200])["day2_vehicle"] is None


def test_total_and_polysomal_contrasts_preserve_culture_indices_and_unpaired_omissions():
    from score_tgfb_contemporaneous_rna import fraction_contrast
    total=[[2,4,8],[4,8,16]]
    poly=[[4,8,16],[4,8,16]]
    r=fraction_contrast(total,poly)
    assert r["total"]["fold"]==2 and r["polysomal"]["fold"]==1 and r["polysomal_over_total"]==.5
    assert r["number_matched_ratio_of_ratios"]==[.5,.5,.5]
    assert len(r["omit_one_per_arm_ratio_of_ratios"])==9
    assert np.allclose(r["omit_one_per_arm_ratio_of_ratios"],.5)


def test_fraction_omission_intervals_keep_an_unpaired_extreme_available():
    from review_tgfb_contemporaneous_myc import independent_omissions
    assert independent_omissions([2,4],[1,3])==[.25,1.5]
