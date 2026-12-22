import math
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from forecast_myc_late_balance import protein_from_births, fold_decomposition


def test_surviving_initial_stock_plus_filtered_new_births():
    loss = .23
    stock = 3.
    assert protein_from_births(stock, lambda t: 0., 9., loss) == pytest.approx(stock*math.exp(-9*loss))
    assert protein_from_births(stock, lambda t: 1.+t, 9., loss) == pytest.approx(
        stock*math.exp(-loss*9) + (10-math.exp(-loss*9))/loss - (1-math.exp(-loss*9))/loss**2)
    assert protein_from_births(stock, lambda t: 10., 0., loss) == stock


def test_factors_multiply_back_to_protein_ratio_with_nonstationary_lag():
    def arm(rna, saturation, protein):
        return {'rna_nM': rna, 'eif4e_saturation': saturation, 'protein_copies': protein,
                'birth_copies_per_s': rna*saturation*2., 'loss_per_s': .25}
    factors = fold_decomposition(arm(2., .6, 10.), arm(1., .8, 8.))
    assert factors['birth_fold'] == pytest.approx(1.5)
    assert factors['RNA_fold']*factors['EIF4E_saturation_fold']*factors['dynamic_lag_fold'] == pytest.approx(1.25)
    assert factors['protein_fold'] == 1.25


def test_transfer_score_uses_matching_nonzero_time_grid():
    from compare_myc_slow_transcription import timecourse
    row=timecourse([1.,4.],[1.,1.],[2.,4.],[24,48])
    assert row['parent_mae_log2']==1 and row['candidate_mae_log2']==.5
    with pytest.raises(ValueError):timecourse([1,2],[1,2],[1],[24,48])
