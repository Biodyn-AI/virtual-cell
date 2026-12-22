import numpy as np
from repeat_drug_dynamics_chronos import contexts, forecast


class FakePipeline:
    quantiles = (0.1, 0.5, 0.9)

    def predict(self, histories, prediction_length, cross_learning, batch_size):
        assert prediction_length == 4 and not cross_learning
        return [
            np.broadcast_to(h[:, -1, None, None], (len(h), 3, 4)) for h in histories
        ]


def test_grouped_histories_restore_order_and_vehicle_by_acquisition():
    bank = {
        "prefix": np.arange(6.0)[:, None] + np.ones((6, 9)),
        "site": np.array(["Meyer"] * 6),
        "plate": np.array(["B", "A", "A", "A", "B", "B"]),
        "line": np.array(["c"] * 6),
        "drug": np.array(["d", "v", "d", "v", "v", "d"]),
        "dose": np.array([3, 0, 4, 0, 0, 2]),
    }
    groups = contexts(bank, bank["prefix"], grouped=True)
    ix, hist = next((ix, h) for ix, h in groups if 2 in ix)
    assert ix == [2] and hist.shape == (2, 9)
    np.testing.assert_array_equal(hist[-1], bank["prefix"][[1, 3]].mean(0))
    for grouped in [True, False]:
        for original_scale in [True, False]:
            np.testing.assert_allclose(
                forecast(FakePipeline(), bank, grouped, original_scale), 0, atol=1e-6
            )
