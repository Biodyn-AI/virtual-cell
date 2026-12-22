from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_coherence_kernel_starts_at_one_and_dispersion_removes_phase_information():
    from reentry_second_day import coherence

    assert coherence(np.array([0.]), 24, .2)[0] == 1.
    assert coherence(np.array([48.]), 24, .3)[0] < coherence(np.array([48.]), 24, .1)[0]


def test_state_at_steady_abundance_is_invariant():
    from reentry_second_day import wave

    times = np.arange(5) * 6.
    later = np.arange(5, 9) * 6.
    amp = np.array([2., -.5])
    stable = np.repeat(amp[:, None], len(times), axis=1)
    for predictions in wave(times, stable, amp, later, 24, .2, 1).values():
        np.testing.assert_allclose(predictions, np.repeat(amp[:, None], len(later), axis=1))


def test_public_predictor_requires_baseline_relative_log2_and_checks_its_horizon():
    from predict_second_day_rna import predict
    import pytest

    response = predict(-1, [0, -.2, -.4, -.8, -1.4], [30, 36])
    np.testing.assert_allclose(response["return_6h"], [-1.2, -1.1])
    with pytest.raises(ValueError, match="zero"):
        predict(1, [3, 4, 5, 6, 7], [30])
    with pytest.raises(ValueError, match="24 to 48"):
        predict(1, [0, 1, 2, 3, 4], [50])
