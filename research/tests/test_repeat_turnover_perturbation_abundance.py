import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_perturbation_abundance import pool_features


def test_common_peptide_log_differences_are_invariant_to_run_loading_and_missing_backbones():
    rows = []
    for gene, seq, level, gain in (
        ("G1", "A", 10, 2),
        ("G1", "B", 100, 2),
        ("G2", "C", 20, 1),
        ("G3", "D", 40, 1),
        ("G4", "E", 80, 1),
    ):
        for arm in (0, 1):
            for rep in (1, 2, 3):
                val = level * (gain if arm else 1)
                rows.append([gene, seq, arm, rep, val * 0.75, val * 0.25])
    # This bright, condition-only peptide cannot identify a change for G2.
    rows.append(["G2", "X", 0, 1, 1e9, 1e9])
    df = pd.DataFrame(
        rows, columns=["gene", "sequence", "arm", "rep", "light", "heavy"]
    )
    genes = ["G1", "G2", "UNKNOWN"]
    x, _, _ = pool_features(df, genes)
    df.loc[(df.arm == 1) & (df.rep == 3), ["light", "heavy"]] *= 7
    z, _, _ = pool_features(df, genes)
    np.testing.assert_allclose(x[:2, 3:6], z[:2, 3:6], atol=1e-12)
    np.testing.assert_allclose(x[0, 3:6], [1, 1, 1], atol=1e-12)
    assert np.isnan(x[2, 3:6]).all() and x[2, -2] == 0
