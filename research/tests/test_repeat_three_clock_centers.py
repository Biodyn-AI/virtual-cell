from repeat_three_clock_centers import match


def test_cardinality_has_priority_over_distance_with_disallowed_pairs():
    manual = [[0, 0], [11, 0]]
    machine = [[0, 1], [0, 9], [90, 90]]
    paired = match(manual, machine, 10)
    assert (
        paired["true_positive"] == 2
        and paired["false_positive"] == 1
        and paired["false_negative"] == 0
    )
    assert match([], machine, 10)["false_positive"] == 3
