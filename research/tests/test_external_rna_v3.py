from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from external_rna_v3 import fit_forecasts


def test_unseen_query_and_pilot_scaling():
    rng = np.random.default_rng(14)
    x = rng.normal(size=(18, 45))
    predictors = {"raw": x, "day6": x * 0.8, "ridge": x * 1.2, "v2": x * 2}
    feedback = x[:12] * 0.12 + np.linspace(-0.1, 0.1, x.shape[1])
    configs, forecasts = fit_forecasts({k:v[:12] for k,v in predictors.items()}, feedback,
                                       {k:v[12:] for k,v in predictors.items()})
    expected = x[12:] * 0.12 + np.linspace(-0.1, 0.1, x.shape[1])
    assert configs["calibrated_transfer"]
    assert np.abs(forecasts["calibrated_transfer"] - expected).mean() < 0.04
    assert np.all(forecasts["unchanged"] == 0)
    assert np.array_equal(forecasts["raw_liu"], x[12:])


def test_contrast_cancels_shared_control_offset():
    from external_rna_v3_small import contrast_forecasts
    rng = np.random.default_rng(18)
    raw = rng.normal(size=(14, 100))
    y = raw[:8] * 0.13
    inputs = {key: raw * scale for key, scale in (("raw",1),("v2",0.9),("ridge",0.85),("liu_bilinear",0.75))}
    train = {key:v[:8] for key,v in inputs.items()}
    q = {key:v[8:]-v[8:].mean(0) for key,v in inputs.items()}
    _, a = contrast_forecasts(train, y, q)
    _, b = contrast_forecasts(train, y + np.arange(100)[None,:]*0.03, q)
    np.testing.assert_allclose(a["contrast_pool"], b["contrast_pool"],atol=1e-8)
    np.testing.assert_allclose(a["contrast_pool"], q["raw"]*0.13,atol=0.01)


def test_sparse_reducer_uses_full_cell_depth_and_skips_unselected_cells(tmp_path):
    import gzip
    import os
    import shutil
    import subprocess
    import pytest
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    env = dict(os.environ)
    older_sdk = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk")
    if older_sdk.exists():
        env["SDKROOT"] = str(older_sdk)
    source = Path(__file__).resolve().parents[1] / "scripts/external_rna_v3_stream.cpp"
    binary = tmp_path / "stream"
    subprocess.run([compiler,"-std=c++17",str(source),"-lz","-o",str(binary)],env=env,check=True)
    matrix = tmp_path/"counts.gz"
    with gzip.open(matrix, "wt") as stream:
        stream.write("%%MatrixMarket matrix coordinate integer general\n3 3 5\n1 1 2\n3 1 2\n2 2 30\n1 3 1\n2 3 4\n")
    features, cells, moments = (tmp_path/n for n in ("genes","cells","out"))
    features.write_text("0\n1\n-1\n")
    cells.write_text("0\n-1\n0\n")
    subprocess.run([str(binary),str(matrix),str(features),str(cells),"1",str(moments)],check=True)
    np.testing.assert_allclose(np.fromfile(moments,dtype=np.float64),[2,.7,.8,.29,.64])
