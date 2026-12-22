import gzip

import numpy as np
import pytest
from repeat_drug_tabicl_data import allocate, authorized_measurements, encode


def test_reserve_assignment_is_donor_disjoint_and_rarity_first():
    possible = {"a": {"A"}, "b": {"B"}, "c": {"A", "B"}, "d": {"A", "B"}}
    result = allocate(possible, set())
    assert result["a"] == "A" and result["b"] == "B"
    assert list(result.values()).count("A") == 2
    assert allocate(dict(reversed(possible.items())), set()) == result


def test_query_center_is_not_parsed(tmp_path):
    p = tmp_path / "measured.csv.gz"
    with gzip.open(p, "wt") as f:
        f.write("family,drug,dose,viability\na,x,1,1.2\na,x,2,FORBIDDEN\na,x,3,0.2\n")
    y = authorized_measurements(p, {("a", "x", 1.0), ("a", "x", 3.0)})
    assert y == {("a", "x", 1.0): 1.2, ("a", "x", 3.0): 0.2}


def test_encoder_rejects_revealed_labels_and_has_no_donor_feature():
    sample = {
        "site": np.array(["s", "s"]),
        "family": np.array(["cal", "held"]),
        "drug": np.array(["g", "g"]),
        "training": np.array([True, False]),
        "concentrations_log10": np.tile(np.arange(5.0), (2, 1)),
        "neighbors": np.array([[1.0, 0.9, 0.4, 0.1], [0.9, 0.8, 0.2, 0.1]]),
        "target_train": np.array([0.7, np.nan]),
    }
    data = encode(sample)
    assert data["train_X"].shape[0] == data["test_X"].shape[0] == 1
    assert not any("family" in str(k) for k in data["features"])
    changed = {**sample, "family": np.array(["different", "identity"])}
    np.testing.assert_equal(encode(changed)["test_X"], data["test_X"])
    with pytest.raises(ValueError, match="held"):
        encode({**sample, "target_train": np.array([0.7, 0.6])})


def test_tabicl_predictor_adds_back_exactly_its_visible_prior():
    from repeat_drug_tabicl_predict import infer

    q = {
        "train_X": np.zeros((2, 1)),
        "test_X": np.zeros((1, 1)),
        "train_y": np.array([0.5, 0.9]),
        "train_linear": np.array([0.3, 0.5]),
        "test_linear": np.array([0.55]),
        "train_hill": np.array([0.3, 0.7]),
        "test_hill": np.array([0.01]),
    }

    def fake(x, y, q, weights, device, n_estimators):
        assert n_estimators == 8
        return {"mean": np.array([y.mean()]), "median": np.array([np.median(y)])}

    pred = infer(q, None, "cpu", model=fake)
    np.testing.assert_allclose(
        pred["values"].ravel(), [0.7, 0.7, 0.85, 0.85, 0.21, 0.21]
    )


def test_drug_scorer_weights_each_family_and_reselects_rivals():
    from repeat_drug_tabicl_score import HALF, NOMINATED, assess

    names = ["robust_stack", "other", "tabicl_direct_median", NOMINATED, HALF]
    predictions = np.array(
        [
            [0.25, 0.25, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.4, 0.4, 0.4],
            [0.5, 0.5, 0.5],
        ]
    )
    summary = assess(
        names,
        predictions,
        np.zeros(3),
        np.array(["a", "a", "b"]),
        np.array(["d", "e", "d"]),
    )
    assert summary["mae"]["robust_stack"] == 0.625
    assert summary["expanded"]["gain"] == pytest.approx(0.1)
    assert summary["expanded"]["family_drug_ci"][0] < 0
    assert summary["original"]["best"] == "other"


def test_boosted_tree_controls_use_donor_disjoint_internal_validation():
    pytest.importorskip("catboost")
    pytest.importorskip("lightgbm")
    pytest.importorskip("xgboost")
    from repeat_drug_tabicl_boosting import fit_one

    rng = np.random.default_rng(42)
    x = rng.normal(size=(90, 4))
    y = (x[:, 0] + x[:, 2]) / 3
    donors = np.repeat(np.arange(30), 3)
    valid = donors % 5 == 0
    for engine in ("xgboost", "lightgbm", "catboost"):
        v, trees = fit_one(engine, "mae", x, y, donors, valid, x[:4])
        assert 1 <= trees <= 400 and v.shape == (4,) and np.isfinite(v).all()
