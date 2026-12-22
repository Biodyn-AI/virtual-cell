from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cycle_transfer_calibration import calibrate_logtime, conditioned_lognormal, calibration_draws


def test_duration_distribution_includes_only_eligible_span_and_shrinks_as_declared():
    prior = np.log([8.0, 12.0])
    local = np.log([18.0, 22.0])
    mu, sd = calibrate_logtime(local, prior, 4.0)
    assert mu == pytest.approx((sum(local) + 2 * sum(prior)) / 6)
    assert sd > 0
    p = conditioned_lognormal(mu, sd, 3, [3, 5, 9])
    assert np.all(np.diff(p) >= 0) and 0 <= p.min() <= p.max() <= 1


def test_reference_sampling_is_blind_to_all_target_cells_and_endpoints():
    cells = [dict(id=f"{g}/{i}", group=g, end=i) for g in ("inc", "low", "emerge") for i in range(8)]
    first = calibration_draws(cells, "low", 4)
    for c in cells:
        c["end"] += 999
    again = calibration_draws(cells, "low", 4)
    assert [[c["id"] for c in s] for s in first] == [[c["id"] for c in s] for s in again]
    assert all(all(c["group"] != "low" for c in sample) for sample in first)
