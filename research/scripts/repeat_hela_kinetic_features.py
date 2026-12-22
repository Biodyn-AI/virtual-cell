"""Construct matched controls for two derived HeLa decay predictions."""
import numpy as np
from repeat_rna_base_washout import predict_decay


def kinetic_feature_control(features, parameters, median_absolute_rate, mode):
    """Keep the original lifetime observations when removing gene-specific decay forecasts."""
    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or x.shape[1] != 61 or not np.isfinite(x).all() or not np.isfinite(median_absolute_rate):
        raise ValueError("Expected the original finite 61-column RNA matrix and calibration rate")
    if mode not in ("full", "drop", "neutral"):
        raise ValueError("Unknown kinetic control")
    # Verify both derived columns against their source measurements before modifying either.
    for rate, forecast, key in ((56, 58, "calibrated"), (57, 59, "absolute")):
        expected = predict_decay(x[:, 2], x[:, rate], 6., *parameters[key])
        if not np.allclose(expected, x[:, forecast], rtol=0, atol=1e-12):
            raise ValueError(f"Original decay forecast in column {forecast} does not match the input rates")
    if mode == "drop":
        return np.delete(x, [58, 59], axis=1)
    output = x.copy()
    if mode == "neutral":
        output[:, 58] = predict_decay(x[:, 2], np.zeros(len(x)), 6., *parameters["calibrated"])
        output[:, 59] = predict_decay(x[:, 2], np.full(len(x), median_absolute_rate), 6., *parameters["absolute"])
    return output
