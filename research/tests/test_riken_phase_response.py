from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_constant_within_phase_expression_recovers_marginal_mixture_change():
    from review_riken_phase_response import mixture
    # First gene is enriched in phase 1; treatment changes RNA mass across phases only.
    totals = np.array([[100,100,100],[50,250,100]])
    counts = np.array([[[20,10,10],[10,25,10]], [[10,10,10],[5,25,10]]])
    marginal, composition, fixed = mixture(counts, totals)
    assert marginal == pytest.approx(composition)
    assert fixed == pytest.approx([0,0])
    assert marginal[0] < 0 and marginal[1] == pytest.approx(0)


def test_uniform_shift_is_preserved_after_phase_standardization():
    from review_riken_phase_response import mixture
    counts = np.array([[[2,3,4],[4,6,8]]])
    marginal, composition, fixed = mixture(counts, np.full((2,3),100))
    assert (marginal[0], composition[0], fixed[0]) == pytest.approx((1.,0.,1.))
