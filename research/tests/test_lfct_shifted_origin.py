from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_reorigin_drops_previous_frame_and_boundary_link():
    from lfct_fields import shift_origin

    view = {"spots": [[0, 10, 0, 0], [1, 20, 1, 1], [2, 30, 2, 2]], "hours": [0, .25, .5],
            "counts": [1, 1, 1], "edges": [[10, 20], [20, 30]]}
    shifted = shift_origin(view, 1)
    assert shifted["edges"] == [[20, 30]]
    assert shifted["spots"] == [[0, 20, 1, 1], [1, 30, 2, 2]]
    assert shifted["hours"] == [0., .25]
