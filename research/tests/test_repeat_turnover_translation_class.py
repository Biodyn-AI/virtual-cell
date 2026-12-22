import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_translation_class import class_features, paired_rate


def test_ambiguous_protein_is_missing_and_overlapping_triplets_are_counted(tmp_path):
    p = tmp_path / "human.fasta"
    p.write_text(
        ">sp|1|X Small ribosomal subunit protein x OS=Homo sapiens GN=MRPS1 PE=1\nAPPPPK\n>sp|2|Y Another protein OS=Homo sapiens GN=DUP PE=1\nADPE\n>sp|3|Z Another protein OS=Homo sapiens GN=DUP PE=1\nAAA\n"
    )
    x = class_features(p, ["MRPS1", "DUP", "NA"])
    np.testing.assert_allclose(x[0], [np.log2(6 / 400), 4 / 6, 2 / 4, 1, 1])
    assert np.isnan(x[1:]).all()


def test_forecast_does_not_read_held_values_and_reconstructs_homogeneous_rates():
    rng = np.random.default_rng(42)
    q6 = rng.uniform(0.25, 0.85, (75, 2))
    q3 = q6**0.5
    obs = q6**4
    z = np.zeros((75, 0))
    fit = np.arange(75) < 50
    before = paired_rate(q3, q6, obs, z, fit)
    obs[~fit] = np.nan
    after = paired_rate(q3, q6, obs, z, fit)
    np.testing.assert_allclose(before, after, atol=1e-12)
    np.testing.assert_allclose(after, np.diff(q6**4, axis=1).ravel(), atol=1e-8)
