import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from review_eif4e_polysomes import fraction_contrasts, signed_rank_presence


def test_contrasts_keep_fraction_and_total_rna_changes_distinct():
    differences=fraction_contrasts([5,6,7,6,6.5,9])
    assert differences == {'total':1.,'light':.5,'heavy':2.,'heavy_minus_light':1.5,'heavy_minus_total':1.}
    with pytest.raises(ValueError):
        fraction_contrasts([1.,2.])


def test_signed_rank_presence_on_small_pm_mm_pairs_and_saturated_mm():
    assert signed_rank_presence([120+x for x in range(11)],[20+x for x in range(11)]) < .04
    assert signed_rank_presence([5.]*5,[25.]*5) > .9
    assert math.isnan(signed_rank_presence([50000.]*6,[48000.]*6))
