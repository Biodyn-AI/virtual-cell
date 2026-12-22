from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_predicts_by_the_median_fold_change_at_requested_clocks():
    from predict_mammary_counts import predict
    import numpy as np

    prefix = {"fields":{"A":{"counts":[1,2]},"B":{"counts":[2,3]},"C":{"counts":[3,4]}}}
    observed = {"target_hours":[30,48],"fields":{"A":{"observed":[3,6]},"B":{"observed":[3,5]},"C":{"observed":[6,8]}}}
    response = predict(prefix, observed, 5, [48,30])
    np.testing.assert_allclose(response["expected_nuclei"], [10.,7.5])
    with pytest.raises(ValueError,match="registered"):
        predict(prefix, observed, 5, [44])
