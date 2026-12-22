import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from review_repeat_motion import reading_points, rebuild, validate_coordinates


def test_independent_source_review_distinguishes_hidden_positions_and_lost_tracks(
    tmp_path,
):
    p = tmp_path / "source.csv"
    p.write_text(
        "cell_line,time,repeat,well,video,TID,x,y\n"
        + "".join(f"HeLa,{i*1200},2,3,7,9,{i},{i*2}\n" for i in range(8))
        + "HeLa,8400,2,3,7,10,99,101\n"
    )
    src = reading_points(p, False)
    assert ("2/3/7/9", 7) not in src
    tr = np.array(["2/3/7/9", "2/3/7/99"])
    target = rebuild(reading_points(p, True), tr, np.zeros(2, int), [7])[:, 0]
    np.testing.assert_equal(target, [[7, 14], [np.nan, np.nan]])
    assert validate_coordinates(target, target) == 0
    with pytest.raises(ValueError):
        validate_coordinates(target, np.nan_to_num(target))
