import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_production_relaxation_handles_equal_and_nearly_equal_time_scales():
    from predict_tgfb_withdrawal import production_response
    # At five days of induction with a five-day RNA half-life, abundance is 1.5.
    expected = math.log2(1 + .25 + math.log(2) / 2)
    for memory in (5, 5 + 1e-10, 5 - 1e-10):
        assert production_response(1, 5, 5, 5, memory) == pytest.approx(expected)


def test_abrupt_stop_and_permanent_production_match_closed_forms():
    from predict_tgfb_withdrawal import production_response
    for gain in (-.8, 0, 2):
        assert production_response(gain, 2, 0, 2, 1) == pytest.approx(math.log2(1 + gain / 2))
        assert production_response(gain, 2, 2, 2, 0) == pytest.approx(math.log2(1 + gain / 4))
        assert production_response(gain, 2, 2, 2, math.inf) == pytest.approx(math.log2(1 + gain * .75))
    with pytest.raises(ValueError):
        production_response(-1.2, 5, 2, 1, 1)


def test_seeded_recovery_interpolates_abundance_and_accepts_repression():
    from predict_tgfb_withdrawal import measured_response
    for seed in (-2., 0., 2.):
        assert measured_response(seed, 0, 3) == pytest.approx(seed)
        assert measured_response(seed, 3, 3) == pytest.approx(math.log2((1 + 2 ** seed) / 2))


def test_fit_weights_clocks_and_durations_equally():
    from score_tgfb_withdrawal import score, fit_decay
    # Duplicating genes at one clock must not make that clock dominate.
    stages = {4: {0: {"a": 1., "b": 1.}, 2: {"a": .585, "b": .585}},
              10: {0: {"a": 1.}, 2: {"a": .585}}}
    assert fit_decay(stages, scaled=False) == 2.
    assert score({4: {2: [6., 6.], 4: [2.]}, 10: {2: [0.]}}) == pytest.approx(2.)
