from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from review_tgfb_matched_cultures import gain_in_every_subset


def test_pairwise_consensus_and_single_culture_sensitivity_are_distinct():
    v=gain_in_every_subset([1.,2.,-.1],.6)
    assert len(v)==7
    assert v["1,2"]==pytest.approx(.6)
    assert v["3"]==pytest.approx(-.6)
    with pytest.raises(ValueError):
        gain_in_every_subset([1.],.6)
