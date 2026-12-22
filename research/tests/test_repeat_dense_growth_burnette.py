from repeat_dense_growth_burnette import physical_role


def test_controls_are_verified_physical_wells_and_marker_remains_separate():
    mapping = {(1, "A3"): 7}
    assert physical_role(3, 1, "B2", mapping) == ("control", 0)
    assert physical_role(3, 1, "A3", mapping) == ("single", 7)
    assert physical_role(1, 1, "B2", mapping) is None
    assert physical_role(3, 1, "K2", mapping) is None
