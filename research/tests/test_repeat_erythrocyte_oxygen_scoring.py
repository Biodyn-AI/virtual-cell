import numpy as np
from repeat_erythrocyte_oxygen_scoring import participant_errors, score_panel


def test_participants_not_draws_each_get_one_vote_and_exact_alias_blocks_superiority():
    y = np.array([50, 51, 50, 80])
    groups = np.array(["a", "a", "a", "b"])
    issue = np.array([[50, 51, 50, 70], [45, 46, 45, 80], [50, 51, 50, 70]])
    people, errors = participant_errors(y, issue, groups)
    assert people.tolist() == ["a", "b"]
    np.testing.assert_array_equal(errors, [[0, 5, 0], [10, 0, 10]])
    out = score_panel(
        y, issue, groups, ["nominee", "other", "identical"], "nominee", 100
    )
    assert out["rank"] == 2
    assert out["aliases"] == ["identical"]
    assert out["all"]["gain"] == -2.5
    assert out["all"]["family_lower"] <= 0
