from pathlib import Path
import sys
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from superiority_carbon_predict import predict


def test_deployment_applies_sealed_weights_without_retuning(tmp_path, monkeypatch):
    import superiority_carbon

    def fixed_bank(x, y, groups, q, blocks):
        basis = np.zeros_like(q)
        for block in blocks.values():
            basis[:, block.start] = 1.0
        return {("early", "fixed"): q, ("unlabeled", "fixed"): basis}, set()

    monkeypatch.setattr(superiority_carbon, "forecast_bank", fixed_bank)

    def reject_refit(*args):
        raise AssertionError("Deployment must retain sealed mixture weights")

    monkeypatch.setattr(superiority_carbon, "train_bank", reject_refit)
    state = dict(
        settings={"early": "fixed", "unlabeled": "fixed"},
        weights={
            "carbon_pool_stack": dict(
                members=["early", "unlabeled"],
                weights={"Ser": [0.25, 0.75], "Gly": [0.5, 0.5]},
            )
        },
    )
    hist = tmp_path / "history.npz"
    np.savez(
        hist,
        x=np.zeros((3, 7)),
        y=np.zeros((3, 7)),
        groups=np.arange(3),
        fit_json=json.dumps(state),
    )
    got = predict({"Ser": [0, 0, 0, 1.0], "Gly": [0, 0, 1.0]}, hist, "amino")
    np.testing.assert_array_equal(got["carbon_pool_stack"]["Ser"], [0.75, 0, 0, 0.25])
    np.testing.assert_array_equal(got["carbon_pool_stack"]["Gly"], [0.5, 0, 0.5])
