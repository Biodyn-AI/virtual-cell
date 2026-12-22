import pytest
from repeat_erythrocyte_dpg_nih import collection_day


def test_reconcile_human_day_zero_against_instrument_identifier():
    assert collection_day("141_Day0_H_RBC+", "Day 01") == 0
    assert collection_day("162_Day7_H_RBC+", "Day 07") == 7
    with pytest.raises(ValueError):
        collection_day("183_Day7_H_RBC+", "Day 14")
