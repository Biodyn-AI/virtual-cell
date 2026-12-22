from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_protein_external_confirmation import calibrated_weights
from repeat_protein_external_data import ratios, breast_accession


def test_conflicting_groups_and_missing_losses():
    one = np.tile([0.0, 0.0, 1.0, 1.0], (8, 1))
    other = 1 - one
    one[0, 3] = np.nan
    w, global_w, _ = calibrated_weights([one, other], np.array([0, 0, 1, 1]), 0.02)
    assert w[0, 0] > w[1, 0] and w[0, 1] < w[1, 1]
    np.testing.assert_allclose(w.sum(0), 1)
    np.testing.assert_allclose(global_w.sum(), 1)


def test_native_scaling_and_strict_accessions():
    assert breast_accession("sp|A0AV02-2|S12A8_HUMAN") is None
    assert breast_accession("sp|A0AV96|RBM47_HUMAN") == "A0AV96"
    x = np.array([0.0, 2.0, 8.0, np.nan])
    assert np.isnan(ratios(x, "log2-positive")[0])
    np.testing.assert_allclose(ratios(x, "log2-positive")[1:3], [1, 3])
    np.testing.assert_allclose(ratios(x, "published"), x, equal_nan=True)


def test_spectral_counts_observability_does_not_change_frozen_stack_inputs():
    from repeat_protein_external_confirmation import calibrated_bank, component_inputs
    from repeat_protein_transfer import pooled_stack

    rng = np.random.default_rng(2026)

    def cohort(n):
        r = rng.normal(size=(n, 9))
        return {
            "rna": r,
            "CCLE": 2 * r + rng.normal(size=r.shape),
            "ProCan": r + rng.normal(size=r.shape),
        }

    s = cohort(80)
    q = cohort(18)
    q["cal"] = np.arange(18) < 10
    q["y"] = q["rna"][q["cal"]] + rng.normal(size=(10, 9))
    q["y"][1, 3] = np.nan
    q["CCLE"][0, :] = np.nan
    q["ProCan"][1, :] = np.nan
    x, seen, _ = component_inputs(s, q)
    c = q["cal"]
    bank = calibrated_bank(x, c, ~c, np.where(seen[c], q["y"], np.nan))
    np.testing.assert_allclose(bank["direct_square_12"], pooled_stack(s, q), atol=1e-10)
    assert all(v.shape == (8, 9) and np.isfinite(v).all() for v in bank.values())
