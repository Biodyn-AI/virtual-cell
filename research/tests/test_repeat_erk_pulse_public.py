import numpy as np
import pandas as pd

from repeat_erk_pulse_public import context_for_group, causal_templates


def test_routed_context_prioritizes_same_acquisition_and_recorded_level():
    f = pd.DataFrame(
        {
            "id": [str(i) for i in range(8)],
            "site": ["s"] * 8,
            "acquisition": ["a"] * 4 + ["b"] * 4,
            "field": ["f"] * 4 + ["g"] * 4,
            "minute": [1, 2, 3, 4, 1, 2, 3, 4],
            "dose_rank": [0.2, 0.3, 0.2, 0.3, 0.2, 0.3, 0.2, 0.3],
        }
    )
    ix = context_for_group(f, "a", 0.2, 4)
    assert len(set(ix)) == 4
    assert {0, 2} <= set(ix)


def test_template_excludes_the_current_physical_event():
    f = pd.DataFrame(
        {
            "site": ["s"] * 4,
            "acquisition": ["a"] * 4,
            "field": ["f"] * 4,
            "minute": [1, 2, 3, 4],
            "dose_rank": [0.5] * 4,
            "response": [1.0, 2.0, 3.0, 4.0],
            "history_count": [0] * 4,
            "personal_median": [np.nan] * 4,
        }
    )
    original, _ = causal_templates(f, f)
    altered, _ = causal_templates(f.assign(response=[1.0e4, 2.0, 3.0, 4.0]), f)
    assert original[0] == altered[0]
