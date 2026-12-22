import numpy as np
from repeat_sparse_count_replicates import physical_pairs


def test_separate_oregon_plates_and_all_krakow_repeats_are_distinct():
    def row(site, plate, line, drug, dose, run, start, end):
        return {
            "site": site,
            "plate": plate,
            "line": line,
            "drug": drug,
            "dose": str(dose),
            "acquisition": run,
            "well": "A1",
            "count48": str(start),
            "count72": str(end),
        }

    rows = [
        row("Oregon", "A", "L", "D", 1, "A", 9, 19),
        row("Oregon", "B", "L", "D", 1, "B", 9, 9),
        row("Oregon", "C", "L", "D", 2, "C", 9, 99),
        row("Oregon", "D", "other", "D", 1, "D", 9, 99),
    ]
    rows += [
        row("Kraków", "37C", "L", "D", 1, f"experiment-{i}", 9, 9 + i * 10)
        for i in range(1, 5)
    ]
    cases = list(physical_pairs(rows))
    org = [c for c in cases if c["mode"] == "other_plates"]
    assert len(org) == 2
    assert {c["donors"] for c in org} == {"A", "B"}
    assert next(c for c in org if c["held"] == "A")["reference"] == 0
    kr = [c for c in cases if c["mode"] == "one_run"]
    assert len(kr) == 4 and len([c for c in cases if c["mode"] == "two_runs"]) == 6
    one = next(c for c in kr if c["held"] == "experiment-1")
    assert np.isclose(one["reference"], 2.0) and "experiment-1" not in one["donors"]
