import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_sparse_growth_archive import analog, nominate


def test_new_site_analog_uses_no_local_late_labels():
    n = 16
    f = pd.DataFrame(
        {
            "site": ["A"] * 8 + ["B"] * 8,
            "drug": ["gemcitabine"] * n,
            "dose": np.tile(np.arange(1, 9), 2),
            "count24": np.arange(n) + 10.0,
            "count48": np.arange(n) + 14.0,
            "count72": np.arange(n) + 19.0,
        }
    )
    X = np.random.default_rng(42).normal(size=(n, 4))
    train = np.arange(n) < 8
    first = analog(f, X, train, ~train)
    f.loc[~train, "count72"] = 100000
    np.testing.assert_equal(analog(f, X, train, ~train), first)
    assert first.shape == (8, 5) and np.isfinite(first).all()


def test_nomination_weights_acquisitions_within_institutions_equally():
    rows = {
        "inst": {
            "a": {"previous_rate": 2.0, "x": 2.0, "y": 1.0},
            "b": {"previous_rate": 1.0, "x": 1.0, "y": 1.1},
        },
        "other": {"c": {"previous_rate": 4.0, "x": 4.0, "y": 3.8}},
    }
    assert nominate(rows, ["x", "y"])[0] == "y"


def test_public_compound_names_link_case_and_recorded_bez235_alias():
    from repeat_sparse_growth_archive import compound_key

    f = pd.Series(
        ["Gemcitabine", " gemcitabine ", "BEZ235", "dactolisib", "Drug01", "Drug10"]
    )
    keys = compound_key(f)
    assert keys[0] == keys[1] and keys[2] == keys[3] and keys[4] != keys[5]
