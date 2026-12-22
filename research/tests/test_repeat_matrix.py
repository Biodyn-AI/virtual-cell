from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_matrix_data import matrices
from repeat_matrix import geometry, transpose


def test_metadata_selects_one_interior_without_using_outcomes():
    grid = pd.MultiIndex.from_product(
        [[1.0, 2.0, 4.0, 8.0, 16.0], [1.0, 3.0, 9.0, 27.0]]
    )
    frame = pd.DataFrame(grid.tolist(), columns=["a", "b"])
    for key, value in dict(
        site="1A", experiment="a", plate="p", line="c", first="12", second="5"
    ).items():
        frame[key] = value
    frame["record"] = np.arange(len(frame))
    rows = matrices(frame)
    assert len(rows) == 1
    assert rows.iloc[0].center == 9
    assert len(set(rows.iloc[0][[f"r{i}" for i in range(8)]])) == 8
    # Without a plate-level way to distinguish repeated wells, this grid is ambiguous.
    assert matrices(pd.concat([frame, frame.iloc[[9]]], ignore_index=True)).empty


def test_surface_recovers_additive_and_bilinear_response_on_uneven_grid():
    a, b = 0.2, 0.7
    z = np.array(
        [[x**2 + 3 * y**2 + 2 * x * y for y in [0, b, 1]] for x in [0, a, 1]]
    ).ravel()
    measured = np.r_[np.delete(z, 4), a, b][None, :]
    np.testing.assert_allclose(geometry(measured)["coons"], z[4])
    np.testing.assert_allclose(geometry(transpose(measured))["coons"], z[4])
    np.testing.assert_array_equal(transpose(transpose(measured)), measured)


def test_equivariant_residual_fits_one_target_per_original_assay():
    from repeat_matrix import fit_equivariant
    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(42)
    x = rng.uniform(size=(20, 10))
    y = geometry(x)["coons"] + 3
    est = fit_equivariant(Ridge(alpha=0.1), x, y, x, "coons")
    np.testing.assert_allclose(est, y)
    np.testing.assert_allclose(
        fit_equivariant(Ridge(alpha=0.1), x, y, transpose(x), "coons"), est
    )


def test_prediction_entry_point_requires_an_ordered_observed_grid():
    from repeat_matrix_predict import query_features
    import pytest

    np.testing.assert_allclose(
        query_features([1, 2, 4], [1, 3, 9], np.arange(8))[0],
        np.r_[np.arange(8), 0.5, 0.5],
    )
    with pytest.raises(ValueError):
        query_features([1, 1, 1], [1, 3, 9], np.arange(8))
