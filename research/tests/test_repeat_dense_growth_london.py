from repeat_dense_growth_london import london_keys


def test_physical_repeats_and_sorting_gates_have_distinct_identifiers():
    entries = [london_keys("2", i) for i in range(12)]
    assert len({r["well"] for r in entries}) == 12
    assert {r["state"] for r in entries} == {"vehicle", "total", "low", "high"}
    assert {r["line"] for r in entries} == {"PEO1"}
    assert {r["dose"] for r in entries if r["state"] != "vehicle"} == {8.5}
    assert london_keys("1", 8)["acquisition"] != london_keys("2", 8)["acquisition"]
