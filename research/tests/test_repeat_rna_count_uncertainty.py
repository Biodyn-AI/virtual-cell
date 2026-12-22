import numpy as np
from repeat_rna_count_uncertainty import scoped_models, paired_training_counts


def test_each_lab_receives_its_own_calibration_and_all_rows_keep_their_order():
    rng = np.random.default_rng(42)
    sites = np.array(["Utrecht", "Boston"] * 55)
    q = np.array(["Boston", "Utrecht", "Utrecht", "Boston"])
    y = np.where(sites == "Utrecht", 0.2, 0.8)
    later = np.column_stack([np.rint(y * 100), np.rint((1 - y) * 100)]).astype(int)
    a = {
        "train_sites": sites,
        "query_sites": q,
        "train_counts": rng.integers(1, 80, (len(y), 8)),
        "query_counts": rng.integers(1, 80, (4, 8)),
        "train_y": y,
        "later": later,
    }
    preds = scoped_models(a, "conventional")
    assert len(preds) == 22
    np.testing.assert_allclose(
        preds["site/direct/forest"], np.where(q == "Utrecht", 0.2, 0.8)
    )
    np.testing.assert_allclose(paired_training_counts(a), y)
