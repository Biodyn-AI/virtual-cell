from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_refer_only_to_relatives_who_already_divided():
    from lineage_clock_skin import relatives, known_intervals

    cells = [
        {"id": "m", "group": "A", "gen": 2, "born": 1, "end": 21},
        {"id": "a", "group": "A", "gen": 3, "born": 21, "end": 35},
        {"id": "b", "group": "A", "gen": 3, "born": 21, "end": 53},
    ]
    links = relatives(cells)
    assert known_intervals(cells[2], 12, links) == (20, None)
    assert known_intervals(cells[2], 18, links) == (20, 14)
    cells[2]["end"] = 999
    assert known_intervals(cells[2], 18, links) == (20, 14)


def test_duplicate_mother_makes_sibling_ambiguous():
    from lineage_clock_skin import relatives, known_intervals

    cells = [{"id": k, "group": "A", "gen": 2, "born": 1, "end": 21} for k in "mn"]
    cells.append({"id": "z", "group": "A", "gen": 3, "born": 21, "end": 55})
    assert known_intervals(cells[-1], 18, relatives(cells)) == (None, None)
