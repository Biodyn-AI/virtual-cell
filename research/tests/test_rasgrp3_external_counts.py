from pathlib import Path
import sys

import pytest
from scipy.stats import beta

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_exact_conditional_ratio_reproduces_single_stratum_clopper_pearson():
    from score_rasgrp3_external import conditional_poisson
    fit=conditional_poisson([(7,3,1.,2.)])
    low,high=beta.ppf(.025,3,8),beta.ppf(.975,4,7)
    assert fit["ratio"]==pytest.approx(3/14)
    assert fit["exact_95_ratio"]==pytest.approx([low/(1-low)/2,high/(1-high)/2])


def test_offsets_conditioned_strata_have_reciprocal_limits_when_arms_are_swapped():
    from score_rasgrp3_external import conditional_poisson
    pairs=[(2,4,.5,2.),(9,3,1.1,.9),(0,0,1.,1.)]
    a=conditional_poisson(pairs)
    b=conditional_poisson([(y,x,fy,fx) for x,y,fx,fy in pairs])
    assert a["ratio"]*b["ratio"]==pytest.approx(1.)
    assert a["exact_95_ratio"]==pytest.approx([1/b["exact_95_ratio"][1],1/b["exact_95_ratio"][0]])
    assert conditional_poisson([(3,0,1.,1.)])["ratio"]==0.
    assert conditional_poisson([(0,3,1.,1.)])["exact_95_ratio"][1] is None
    assert conditional_poisson([(0,0,1.,1.)])["identified"] is False
    with pytest.raises(ValueError):
        conditional_poisson([(1,0.5,1.,1.)])


def test_independent_generating_function_balances_score_and_reproduces_tail_sums():
    from review_rasgrp3_source_transfer import read_sampling_check
    upper,lower,score=read_sampling_check([(1,1,1.,2.),(2,0,1.,1.)],1.)
    # One treated event from four total events, with success probabilities 2/3, 2/3, 1/2, 1/2.
    assert upper==pytest.approx(1-1/36)
    assert lower==pytest.approx(7/36)
    assert score==pytest.approx(4/3)
