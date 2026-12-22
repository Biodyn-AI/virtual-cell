from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_new_site_uses_the_same_previously_selected_weights_and_ablations():
    from repeat_fibroblast_respiration_score import (
        COMPONENTS,
        NOMINEE,
        frozen_predictions,
    )

    lookup = dict(
        zip(
            COMPONENTS,
            [np.array([2.0, 4.0]), np.array([3.0, 9.0]), np.array([4.0, 16.0])],
        )
    )
    for k in (
        "classical/native/kinetic/group",
        "tabicl/full/sample/direct/median/group_only",
        "classical/native/kinetic/no_shrinkage",
        "tabicl/full/sample/direct/median/raw_adjusted",
        "tabicl/full/well/direct/median",
        "classical/native/kinetic/no_identity",
        "tabicl/no_identity/sample/direct/median/well_adjusted",
        "kumo_large/no_identity/well/direct/median",
    ):
        lookup[k] = np.zeros(2)
    names, values = frozen_predictions(lookup, np.array([0.2, 0.3, 0.5]))
    np.testing.assert_allclose(values[:, names.index(NOMINEE)], [3.3, 11.5])
    np.testing.assert_allclose(values[:, names.index("ablation/no_donor")], [0.0, 0.0])
