from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_inversion_reverses_the_dose_gated_first_order_stock_and_clips_extremes():
    from forecast_tgfb_rna_amplitude import donor_log, rna_fold
    from math import log2
    for gain,gate in [(.7,.55),(-.25,.55),(0.,1.)]:
        y=rna_fold(gain*gate,2*1440,1000)
        assert donor_log(y,2,1000,gate)==pytest.approx(log2(1+gain))
    assert donor_log(9,1,1000,.1)==2
    assert donor_log(-9,1,1000,.1)==pytest.approx(log2(.05))


def test_median_allows_one_vote_per_donor_and_retains_minimum_study_count():
    from forecast_tgfb_rna_amplitude import birth_gain
    assert birth_gain([1.,1.],0)==0
    assert birth_gain([1.,1.,-1.],2)==0
    assert birth_gain([1.,1.,-1.],0)==1.


def test_three_doses_share_one_study_vote_and_threshold_is_strict():
    from score_tgfb_rna_amplitude import summarize_genes
    studies={"RIKEN":{"g":{"gain":.06},"h":{"gain":.05}},"Florida":{"g":{"gain":.04},"h":{"gain":.6}}}
    target=summarize_genes(studies,["g","h"])
    assert target["replicated"]==[]
    assert target["by_gene"]["g"]["wins"]==["RIKEN"] and target["by_gene"]["h"]["wins"]==["Florida"]
