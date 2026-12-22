import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_dense_growth_support import compare


def test_history_defines_ranges_and_input_never_reads_held_measurements():
    f = pd.DataFrame(
        {
            "site": ["lab1", "lab2", "new"],
            "role": ["control", "primary", "primary"],
            "is_history": [True, True, False],
            "institution": ["A", "B", "new"],
            "count0": [1, 2, 100],
            "count24": [1, 2, 100],
            "count48": [1, 2, 100],
            "count72": ["unread"] * 3,
        }
    )
    q = compare(f)
    assert q["historical_groups"] == 2
    new = q["receiving"]["new/primary"]
    assert new["fields"]["log2_count48"]["above_historic_max"] == 1
    assert new["fields"]["last_day_log2_change"]["outside_empirical_98_percent"] == 0
