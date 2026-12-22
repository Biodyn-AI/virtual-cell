import numpy as np
import pytest
from repeat_turnover_kumo_parity import compare, masked_batch


def test_first_complete_original_batch_and_only_observed_calibration_labels():
    n = 261
    ids = np.array([f"p{i}" for i in range(n)])
    train = np.arange(n) < 3
    y = np.where(train, 0.4, np.nan)
    features = {
        "ids": ids,
        "train": train,
        "test": ~train,
        "y": y,
        "full": np.arange(2 * n).reshape(n, 2),
    }
    names = np.array(["full/direct/quantile_average", "full/direct/median"])
    bank = {
        "ids": ids[~train],
        "train_ids": ids[train],
        "names": names,
        "values": np.tile([0.3, 0.6], (n - 3, 1)),
    }
    packet, reference = masked_batch(features, bank)
    assert packet["query_ids"].tolist() == ids[3:259].tolist()
    assert packet["train_y"].shape == (3,)
    assert reference.shape == (256, 2)
    assert (reference[0] == [0.6, 0.3]).all()
    with pytest.raises(ValueError):
        masked_batch(features, bank | {"ids": np.roll(bank["ids"], 1)})
    with pytest.raises(ValueError):
        masked_batch(features | {"y": np.nan_to_num(y)}, bank)


def test_comparison_rejects_one_outlier_nonfinite_and_nonmatching_dimensions():
    reference = np.zeros((256, 2))
    assert compare(reference, reference + 1e-8)["passed"]
    outlier = reference.copy()
    outlier[4, 0] = 0.001
    assert not compare(reference, outlier)["passed"]
    with pytest.raises(ValueError):
        compare(reference, reference[:1])
    with pytest.raises(ValueError):
        compare(reference, reference + np.nan)
