import numpy as np
from repeat_rna_joint_rate import joint_anchor
from repeat_rna_reference import learners, reference_design
from repeat_rna_splicing_model import fractions


def test_anchor_and_features_only_use_training_site_labels():
    import pandas as pd

    counts = np.array([[85, 15, 5, 5, 72, 28, 4, 6], [44, 56, 4, 6, 32, 68, 3, 7]])
    packet = {}
    for role in ("train", "query"):
        packet[role + "_counts"] = counts.copy()
        packet[role + "_sites"] = np.array(["Utrecht", "Boston"])
        packet[role + "_genes"] = np.array(["a", "missing"])
    packet["train_y"] = np.array([0.60, 0.21])
    ref = pd.DataFrame(
        {
            lab + "_" + col: [v]
            for lab in ("Yale", "Vienna")
            for col, v in zip(
                ("centered", "lograte", "uncertainty_log_kdeg", "reads", "replicates"),
                (0.0, -2.0, 0.3, 60.0, 1.0),
            )
        },
        index=["a"],
    )
    design = reference_design(packet, ref)
    s2 = fractions(counts[:, 4:])[1]
    expected = [
        joint_anchor(
            counts[i : i + 1],
            np.zeros(1),
            -np.log(packet["train_y"][i] / s2[i]),
            0.12,
            0.5,
            True,
        )[0]
        for i in range(2)
    ]
    np.testing.assert_array_equal(design["query_X"][:, -1], design["query_anchor"])
    np.testing.assert_allclose(design["query_anchor"], expected)
    np.testing.assert_array_equal(design["query_coverage"], [2, 0])
    packet["query_y"] = np.array([0.99, 0.99])
    np.testing.assert_array_equal(
        reference_design(packet, ref)["query_X"], design["query_X"]
    )


def test_same_features_and_targets_reach_all_scope_and_residual_modes():

    calls = []

    class Constant:
        def fit(self, x, y):
            calls.append((x.copy(), y.copy()))
            return self

        def predict(self, q):
            return np.zeros(len(q))

    design = {
        "train_X": np.arange(6).reshape(3, 2),
        "query_X": np.ones((3, 2)),
        "train_sites": np.array(["Utrecht", "Boston", "Boston"]),
        "query_sites": np.array(["Boston", "Utrecht", "Berlin"]),
    }
    design.update(
        train_y=np.array([0.4, 0.5, 0.6]),
        train_anchor=np.array([0.1, 0.2, 0.3]),
        query_anchor=np.array([0.2, 0.3, 0.4]),
    )
    import pytest

    with pytest.raises(ValueError, match="sites"):
        learners(design, lambda _: {"constant": Constant()})
    design["query_sites"][-1] = "Boston"
    forecasts = learners(design, lambda _: {"constant": Constant()})
    assert len(forecasts) == 4 and len(calls) == 6
    np.testing.assert_array_equal(
        forecasts["reference/site/residual/constant"], design["query_anchor"]
    )
