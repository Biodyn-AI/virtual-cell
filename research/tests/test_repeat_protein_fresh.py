from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_protein_fresh import residual_features, fit_coefficients
from repeat_protein_fresh_data import sample_label, accession


def test_source_offset_and_scale_preserve_residual_signal():
    rng = np.random.default_rng(42)
    r = rng.normal(size=(130, 12))
    extra = rng.normal(size=r.shape)
    inputs = dict(
        rna=r,
        CCLE=5 + r + extra,
        ProCan=75 + 6 * (r + extra) + rng.normal(size=r.shape) * 0.2,
    )
    q = {k: v[:12] for k, v in inputs.items()}
    f, quality, _ = residual_features(inputs, q)
    assert np.corrcoef(f[..., 1].ravel(), f[..., 2].ravel())[0, 1] > 0.95
    assert min(quality) > 0.8
    for k in ("CCLE", "ProCan"):
        inputs[k] = inputs[k] * 5 + 14
        q[k] = q[k] * 5 + 14
    again, _, _ = residual_features(inputs, q)
    np.testing.assert_allclose(f, again, atol=1e-8)


def test_target_nan_excludes_its_input_row_and_zero_ridge_fits_exactly():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(35, 4, 3))
    b = np.array([0.6, 0.2, 0.3])
    y = x @ b + 2
    y[0, 0] = np.nan
    w, intercept = fit_coefficients(x, y, np.zeros((4, 3)), 0)
    np.testing.assert_allclose(w, np.broadcast_to(b, (4, 3)), atol=1e-6)
    np.testing.assert_allclose(intercept, 2.0, atol=1e-6)


def test_assay_rows_and_aliases():
    assert accession("Lawrence", ">sp|P06733|ENOA_HUMAN Enolase") == "P06733"
    assert sample_label("Guo", "BR_MDAMB231_b") == "MDAMB231"
    assert sample_label("Lawrence", "Tumor_A") is None


def test_deployable_stack_and_residual_cli_match_scored_rules(tmp_path):
    from repeat_protein_fresh import fit, NOMINEE
    from repeat_protein_transfer import predict

    rng = np.random.default_rng(59)

    def cohort(n, offset):
        r = rng.normal(size=(n, 16))
        return dict(
            rna=r,
            CCLE=r + rng.normal(size=r.shape),
            ProCan=r + rng.normal(size=r.shape),
            target=np.asarray([f"protein_{i}" for i in range(16)]),
            families=np.asarray([f"F{i+offset}" for i in range(n)]),
        )

    src = cohort(75, 0)
    d = cohort(24, 100)
    d["y"] = d["rna"] + rng.normal(size=d["rna"].shape)
    q = cohort(18, 200)
    q["cal"] = np.arange(18) < 9
    q["y"] = q["rna"][q["cal"]] + rng.normal(size=(9, 16))
    for k, obj in (("source", src), ("query", q), ("dev", d)):
        np.savez(tmp_path / (k + ".npz"), **obj)
    predict(
        tmp_path / "source.npz",
        tmp_path / "query.npz",
        tmp_path / "forecast.npz",
        [tmp_path / "dev.npz"],
    )
    actual = np.load(tmp_path / "forecast.npz")
    frozen = fit(src, [d], q)
    for k in ("direct_stack_pooled", NOMINEE):
        np.testing.assert_allclose(actual[k], frozen[k], rtol=1e-10)
    np.testing.assert_array_equal(actual["families"], q["families"][~q["cal"]])
