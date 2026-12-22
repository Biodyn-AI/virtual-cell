import pandas as pd
from repeat_native_growth_replicates import compare


def test_a_second_field_is_a_sampling_reference_and_the_other_well_is_distinct():
    rows = []
    for well in ("A1", "A2"):
        for field in ("1", "2"):
            rows.extend(
                [
                    {
                        "acquisition": "d",
                        "line": "X",
                        "physical_group": well,
                        "field": field,
                        "condition": "medium",
                        "hour": 24,
                        "count": 15,
                    },
                    {
                        "acquisition": "d",
                        "line": "X",
                        "physical_group": well,
                        "field": field,
                        "condition": "medium",
                        "hour": 36,
                        "count": 31,
                    },
                ]
            )
    result = compare(pd.DataFrame(rows))
    medium = result["medium"]
    assert medium["fields_within_wells"]["matched_pairs"] == 2
    assert medium["different_wells_same_date"]["matched_pairs"] == 1
    assert medium["different_wells_same_date"]["mean_absolute_log2_difference"] == 0
