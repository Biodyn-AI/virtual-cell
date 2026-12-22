from repeat_erythrocyte_oxygen_history import unique_sample


def test_repeated_lis_rows_must_agree_and_coox_scope_is_explicit():
    fields = {"po2": {"55"}, "pco2": {"39"}, "ph": {"7.4"}, "sat": {"87"}}
    payload = unique_sample(fields)
    assert payload["so2"] == 87 and not payload["coox_panel"]
    fields["methb"] = {"1.4"}
    assert unique_sample(fields)["coox_panel"]
    fields["po2"].add("145")
    assert unique_sample(fields) is None
