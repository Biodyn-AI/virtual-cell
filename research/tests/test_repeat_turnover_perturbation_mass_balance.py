import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_perturbation_mass_balance import new_pool_fraction, old_slopes


def test_closed_form_equals_seven_explicit_old_and_new_pool_updates():
    old, new = np.array([4.0, 3.0]), np.array([0.3, 0.8])
    survival, synthesis = np.array([1.0, 0.7]), np.array([1.0, 0.4])
    early = old / (old + new)
    old, new = old * survival, new * survival + synthesis
    six = old / (old + new)
    for _ in range(6):
        old, new = old * survival, new * survival + synthesis
    np.testing.assert_allclose(
        new_pool_fraction(early, six, survival), old / (old + new)
    )


def test_sample_loading_does_not_create_a_gene_specific_old_pool_slope():
    records = []
    for arm in (0, 1):
        for hr in (3, 6):
            for rep in (1, 2, 3):
                load = (rep + arm + 1) * (2 if hr == 6 else 1)
                for gene in ("A", "B", "C"):
                    for peptide in ("P1", "P2"):
                        old = (0.25 if gene == "A" else 0.5) if hr == 6 else 0.5
                        records.append(
                            (gene, peptide, arm, rep, hr, load * old, load * (1 - old))
                        )
    X = pd.DataFrame(
        records, columns=["gene", "sequence", "arm", "rep", "hour", "light", "heavy"]
    )
    corrected, raw, support, _ = old_slopes(X, ["A", "B", "MISSING"])
    np.testing.assert_allclose(corrected[:2], [[-1, -1], [0, 0]], atol=1e-12)
    np.testing.assert_allclose(raw[:2], [[0, 0], [1, 1]])
    assert np.isnan(corrected[2]).all()
    np.testing.assert_array_equal(support, [[2, 2], [2, 2], [0, 0]])
