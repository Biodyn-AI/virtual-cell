import numpy as np
import pytest
from repeat_label_free_count_transfer import contrast_bank


def fake(count):
    return {
        "native_area_test_d30": count / 100,
        "native_count_test_d30": count,
        "source_width": 80,
        "source_height": 60,
        "area_r2_t1": 3 * count,
        "peak_bright_r2_t1": count,
        "style_m_0": 1 + count / 100,
    }


def test_source_offsets_and_query_batch_have_no_effect_on_other_queries():
    history = [
        ([fake(i) for i in [3, 5, 9, 10, 20, 19]], np.array([3, 5, 9, 10, 20, 19]) * 2)
    ]
    cal = [fake(i) for i in [4, 8, 11, 14, 17, 21]]
    y = [4, 8, 11, 14, 17, 21]
    query = [fake(7), fake(16)]
    a = contrast_bank(history, cal, y, query)
    b = contrast_bank(history, cal, y, query + [fake(55)])
    assert all(np.isfinite(v).all() for v in a.values()) and all(
        np.allclose(a[k], b[k][:2]) for k in a
    )
    assert abs(a["coupled/optical_prior"][0] - 7) < 3
    assert "ablation/no_optical_prior" in a and "generic/local_ridge" in a
    with pytest.raises(ValueError):
        contrast_bank([], cal, y, query)
