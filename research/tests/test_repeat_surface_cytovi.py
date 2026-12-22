"""Synthetic-only tests for the official CPU CytoVI comparison."""
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.repeat_surface_cytovi import count_cdf, issue, scaled_panel


def example(seed=1):
    rng = np.random.default_rng(seed)
    x = rng.poisson(5, size=(128,20))
    y = rng.poisson(x[:,:7]+1)
    query = rng.poisson(5, size=(768,20))
    return dict(x=x, y=y, query=query, ids=np.array([f"cell-{i}" for i in range(len(query))]))


def test_missing_cells_do_not_contribute_to_target_scaling():
    packet = example()
    packet["y"][:,0] = 0
    counts, mask, mean, scale = scaled_panel(packet["x"],packet["y"],packet["query"])
    assert counts.shape == mask.shape == (896,27)
    assert mask[:128].all() and mask[:, :20].all() and not mask[128:,20:].any()
    assert not counts[128:,20:].any()
    np.testing.assert_allclose(mean, np.log1p(packet["y"]).mean(0))
    assert (scale > 0).all() and np.isfinite(counts).all()


def test_grid_conversion_handles_negative_samples_and_overflow():
    raw = np.array([-.2,.49,.51,1.49,1.51,2049.])
    samples = np.log1p(raw)[None,None,:]
    cdf = count_cdf(samples, np.zeros(1), np.ones(1))
    np.testing.assert_allclose(cdf[0,0,[0,1,2,-1]], [2/6,4/6,5/6,5/6])


def test_official_cpu_prediction_restarts_and_is_bound_to_input(tmp_path):
    if importlib.util.find_spec("scvi") is None:
        pytest.skip("Optional scvi-tools installation required")
    source, dest = tmp_path/"synthetic.npz", tmp_path/"out"
    np.savez(source,**example())
    issue(source,dest)
    file = dest/source.name
    with np.load(file) as saved:
        assert saved["source"] == hashlib.sha256(source.read_bytes()).hexdigest()
        np.testing.assert_equal(saved["ids"], example()["ids"])
        cdf = saved["cdf"]
        assert cdf.shape == (768,7,64) and cdf.dtype == np.float32
        assert np.isfinite(cdf).all() and (np.diff(cdf) >= 0).all()
        assert cdf.min() >= 0 and cdf.max() <= 1 and cdf.std(axis=0).max() > .01
    old = file.stat().st_mtime_ns
    issue(source,dest)
    assert old == file.stat().st_mtime_ns
    np.savez(source,**example(2))
    with pytest.raises(ValueError,match="changed"):
        issue(source,dest)
