import numpy as np
from repeat_painting_scaffold import chemical, verified
from repeat_painting_scaffold_review import resample


def test_salts_and_enantiomers_have_same_ring_scaffold():
    a = chemical("C[C@H](O)c1ccccc1.[Na+]")
    b = chemical("C[C@@H](O)c1ccccc1")
    assert a["scaffold"] == b["scaffold"] == "c1ccccc1"
    assert a["connectivity"] == b["connectivity"]
    assert a["parent_key"] != b["parent_key"]
    assert chemical("CCCC")["scaffold"] == "[acyclic]"


def test_public_identity_requires_consistency_and_accepts_verified_inchi():
    ethanol = {
        "Metadata_SMILES": "C",
        "Metadata_InChI": "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3",
        "Metadata_InChIKey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
    }
    mapped, status = verified([ethanol])
    assert status == "InChI" and mapped["verified_inchi"]
    assert mapped["parent_key"] == ethanol["Metadata_InChIKey"]
    wrong = {**ethanol, "Metadata_InChIKey": "X"}
    assert verified([wrong]) == (None, "unverified_structure")
    assert verified([ethanol, wrong]) == (None, "conflicting_or_missing_key")


def test_crossed_groups_keep_pairs_together_and_reselect_competitor():
    # A and B have identical errors. All draws preserve their tie.
    loss = np.array([[0, 0, 1], [1, 1, 0], [0.3, 0.3, 0.2], [0.4, 0.4, 0.7]])
    codes = np.array([0, 0, 1, 1])
    plate = np.array([[1.0, 0, 1, 0], [0, 1, 0, 1]])
    x = resample(loss, codes, [plate], n=100, rng=np.random.default_rng(42))
    assert np.allclose(x[:, 0], x[:, 1])
    assert np.all(x[:, 0] - np.min(x[:, 1:], axis=1) >= 0)


def test_crossed_remeasurement_matches_bruteforce():
    from repeat_painting_scaffold_review import resampled_observations

    raw = np.array([[[0.0], [1.0]], [[4.0], [np.nan]]])
    pred = np.array([[[1.0], [2.0]], [[3.0], [0.5]]])
    w = np.array([[1.0, 2.0], [3.0, 1.0], [0.0, 0.0]])
    plate = np.array([[1, 1], [0, 2], [1, 1]])
    got = resampled_observations(raw, pred, 0, w, plate)
    # First draw uses both plates and both compounds. Second omits compound 1.
    np.testing.assert_allclose(got, [[0, (-1 + 2 * (-1.5)) / 3], [0, -1.0]])
