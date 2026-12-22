from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))


def test_promoter_inverts_accumulated_abundance_and_bounds_an_unachievable_drop():
    from forecast_yap_native_response import depleted_multiplier
    assert depleted_multiplier(.2,.5) == pytest.approx(.375)
    assert depleted_multiplier(.7,.5) == .125
    assert depleted_multiplier(.2,1.) == 1.
    with pytest.raises(ValueError):
        depleted_multiplier(1.,.5)


def test_rna_score_preserves_pairing_and_size_factor_direction():
    from score_yap_native_response import paired
    assert paired([10,20,40,20,40,80],[1,1,1,4,4,4]) == [-1.]*3
    with pytest.raises(ValueError):
        paired([1,0,1,1,1,1],[1]*6)
