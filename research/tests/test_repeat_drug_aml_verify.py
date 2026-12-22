import io
import json
import subprocess
import sys

import numpy as np
from repeat_drug_aml_verify import ORACLE


def test_streamed_verifier_respects_registered_family_tail_and_replicates():
    rng = np.random.default_rng(16)
    f = np.repeat(np.arange(4), 3)
    d = np.tile(np.arange(3), 4)
    y = rng.normal(size=12)
    v = np.stack([y + 0.125, y + 0.50, y + 0.75])
    b = io.BytesIO()
    np.savez(b, pred=v, actual=y, donor=f, drug=d, candidate=0, draws=123, alpha=0.004)
    got = json.loads(
        subprocess.run(
            [sys.executable, "-c", ORACLE],
            input=b.getvalue(),
            capture_output=True,
            check=True,
        ).stdout
    )
    assert got["draws"] == 123 and got["alpha"] == 0.004 and got["rank"] == 1
    np.testing.assert_allclose(got["crossed_975"], [0.375, 0.375])
    assert np.isclose(got["sequence_lower"], 0.375)
