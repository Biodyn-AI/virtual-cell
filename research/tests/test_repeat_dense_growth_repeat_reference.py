from repeat_dense_growth_repeat_reference import call_table, growth


def test_severe_declines_use_original_count_scale():
    assert call_table([70, 20, 90], [60, 80, 85], [100, 100, 100], 0.25) == {
        "groups": 3,
        "observed": 2,
        "called": 1,
        "true_positives": 1,
        "false_positives": 0,
        "missed": 1,
    }
    assert growth(9, 19) == 1
