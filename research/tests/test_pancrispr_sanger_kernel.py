from pathlib import Path
import sys
import numpy as np
from sklearn.kernel_ridge import KernelRidge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pancrispr_sanger_kernel import predict_kernels, kernel_inputs


def test_gaussian_forecast_matches_direct_reference_and_constant_targets():
    x = np.array([[0, 1], [2, 1], [1, 3], [3, 2], [5, 4]], float)
    q = np.array([[1, 2], [-1, 0]], float)
    y = np.column_stack(([1, 0, 2, 1, 3], np.ones(5)))
    train, query, bandwidth = kernel_inputs(x, q)
    reference = KernelRidge(alpha=0.3, kernel="rbf", gamma=1 / bandwidth).fit(
        train, y - y.mean(0)
    )
    actual = predict_kernels(x, y, q)
    np.testing.assert_allclose(
        actual["gaussian_1_penalty_0.3"],
        reference.predict(query) + y.mean(0),
        rtol=1e-6,
        atol=1e-6,
    )
    assert len(actual) == 12
    for v in actual.values():
        np.testing.assert_equal(v[:, 1], [1, 1])
