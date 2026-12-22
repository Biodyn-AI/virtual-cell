import numpy as np
import pytest
from repeat_turnover_treated_control_noise import triple_diagnostic


def test_shared_control_correlation_is_artifactual_with_independent_noisy_replicates():
    rng = np.random.default_rng(42)
    latent = rng.normal(0.6, 0.05, 900)
    c = latent[:, None] + rng.normal(0, 0.1, (900, 3))
    t = latent[:, None] + rng.normal(0, 0.05, (900, 3))
    d = triple_diagnostic(c, t, list("ABC"), list("ABC"))
    assert len(d["triples"]) == 6
    assert d["same_control_rho"] < -0.55 and abs(d["independent_control_rho"]) < 0.12
    assert all(
        v["predictor_control"] != v["independent_control"]
        and v["treated_culture"]
        not in (v["predictor_control"], v["independent_control"])
        for v in d["triples"]
    )
    with pytest.raises(ValueError):
        triple_diagnostic(c, t, ["A", "A", "C"], list("ABC"))
