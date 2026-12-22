import pytest
from repeat_dense_growth_cote import nuclear_count


def test_source_annotation_preserves_count_and_flags_ambiguity():
    assert nuclear_count("210*") == (210, True)
    assert nuclear_count("317") == (317, False)
    assert nuclear_count(None) == (None, False)
    with pytest.raises(ValueError):
        nuclear_count("21%")
