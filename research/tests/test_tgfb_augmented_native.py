from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_13_donor_gains_reconstruct_every_presealed_early_forecast():
    from simulate_tgfb_six_day_native import augmented_birth_gains, CONSENSUS, RESULTS, read_json
    from forecast_tgfb_lab_consensus import rna_fold
    parent = read_json(CONSENSUS)
    expected = read_json(RESULTS/"tgfb_rna_amplitude_forecast.json.gz")["by_Grenoble_pM"]["160"]["Houston"]
    gains = augmented_birth_gains(parent)
    assert set(gains) == set(parent["gains"]) and "MYC" not in gains
    assert any(abs(gains[g]-parent["gains"][g]) > .05 for g in gains)
    for d, point in expected.items():
        assert max(abs(rna_fold(gains[g], int(d)*1440, parent["half_minutes"][g])
                       -row["augmented_two_zeros"]) for g,row in point.items()) < 1e-12
    assert np.isfinite(list(gains.values())).all()


def test_augmented_score_compares_both_models_on_the_same_genes_and_clocks():
    from score_tgfb_augmented_native import summarize
    records = {"1":{"A":(.4,.1,.2),"B":(-.1,0.,-.1)}, "2":{"A":(-.3,-.1,-.2)}}
    scores = summarize(records, {"A","B","unobserved"})
    assert scores["eligible_by_day"] == {"1":2,"2":1}
    assert np.isclose(scores["study_MAE"]["augmented"], .1)
    assert np.isclose(scores["study_MAE"]["constant"], .275)
    assert scores["gene_gains"]["A"]["augmented"] > scores["gene_gains"]["A"]["parent"]
