from repeat_morphology_mass_endpoint_review import nearest


def test_native_endpoint_tie_missing_and_ambiguity():
    assert nearest([7 + 5 / 6, 8 + 1 / 6], 8) == 0
    assert nearest([7, 9], 8) is None
    assert nearest([8, 8, 8.1], 8) is None
