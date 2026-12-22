from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_motion_data import histories, root_track


def test_issue_does_not_depend_on_future_presence():
    a = pd.DataFrame(
        dict(
            movie="m",
            well="w",
            family="f",
            track="a",
            step=np.arange(7),
            x=np.arange(7),
            y=0,
        )
    )
    z = histories(a)
    assert z["pos"].shape == (1, 7, 2)
    assert z["issue"].tolist() == [0]
    with pytest.raises(ValueError):
        histories(pd.concat([a, a.iloc[:1]]))
    with pytest.raises(ValueError):
        histories(a.assign(step=np.arange(1, 8)))


def test_parent_chain_not_a_new_family():
    assert root_track(8, {8: 4, 4: 2, 2: 0}) == 2
    with pytest.raises(ValueError):
        root_track(8, {8: 4, 4: 8})
