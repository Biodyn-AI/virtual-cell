import numpy as np
from repeat_p53_nutlin_score import summarize_fields


def test_many_fields_matches_explicit_group_resampling():
    from repeat_p53_radiation_score import summarize

    values = np.arange(24, dtype=float).reshape(6, 4)
    names = ["nominee", "baseline", "trend", "mean"]
    labels = [str(i) for i in range(len(values))]
    observed = summarize_fields(names, "nominee", values, values, labels)
    reference = summarize(names, "nominee", values, values, labels)
    assert observed == reference
