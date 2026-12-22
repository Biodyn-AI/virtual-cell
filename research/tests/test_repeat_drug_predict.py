import numpy as np
import pytest
from repeat_drug_predict import make_query


def test_query_excludes_all_test_labels_and_retains_traceable_inputs():
    bank = dict(
        site=np.array(["Broad", "Broad"]),
        family=np.array(["patient1", "patient2"]),
        drug=np.array(["x", "x"]),
        training=np.array([True, False]),
        concentrations_log10=np.zeros((2, 5)),
        neighbors=np.ones((2, 4)),
        target_train=np.array([0.6, 123.0]),
    )
    query = make_query(
        bank, "Broad", "x", [0.01, 0.03, 0.1, 0.3, 1], [0.99, 0.91, 0.53, 0.2]
    )
    assert query["training"].tolist() == [True, False]
    assert query["family"].tolist() == ["patient1", "new_query"]
    assert np.isnan(query["target_train"][-1])
    assert np.allclose(query["neighbors"][-1], [0.99, 0.91, 0.53, 0.2])
    with pytest.raises(ValueError, match="increasing"):
        make_query(
            bank, "Broad", "x", [1, 0.3, 0.1, 0.03, 0.01], [0.99, 0.91, 0.53, 0.2]
        )
