import numpy as np
import pytest
from repeat_label_free_count_foundation import inputs


def test_style_compression_uses_local_calibration_only_and_ignores_outcomes():
    rows = [
        {
            "field": str(i),
            "role": "calibration" if i < 4 else "held",
            "count": i,
            "features": {
                "peak_dark_r2_t1": 3 + i,
                "area_r2_t1": 2 * i,
                "source_width": 40,
                "source_height": 60,
                "style_net_0": i + 1,
                "style_net_1": 5 - i,
            },
        }
        for i in range(5)
    ]
    del rows[-1]["count"]
    x, y, q, ids = inputs(rows, "style_pca")
    assert ids == ["4"] and x.shape[0] == 4 and np.isfinite(q).all()
    rows[-1]["features"]["style_net_0"] = 50
    new, _, z, _ = inputs(rows, "style_pca")
    assert (
        np.array_equal(new, x)
        and not np.array_equal(q, z)
        and np.array_equal(y, [0, 1, 2, 3])
    )
    rows[-1]["count"] = 12
    with pytest.raises(ValueError):
        inputs(rows, "style_pca")
