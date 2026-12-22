import numpy as np
import pytest
from repeat_label_free_count_native import object_features


def test_counts_unique_instances_including_edges_and_reports_measured_area():
    mask = np.array([[0, 3, 3], [8, 0, 0]])
    features = object_features(mask, np.array([-0.8, 0.6]), "public", 30)
    assert features["native_count_public_d30"] == 2
    assert features["native_area_public_d30"] == 0.5
    assert features["style_public_0"] == pytest.approx(0.2)
    assert "style_public_0" not in object_features(mask, np.ones(2), "public", 15)
