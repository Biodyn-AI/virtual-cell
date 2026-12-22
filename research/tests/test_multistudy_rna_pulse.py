from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from fit_multistudy_rna_pulse import stock, fit_amplitude


def test_stock_conserves_baseline_and_recovers_after_a_finite_input():
    assert stock(0., 60., 1., 60.) == 1.
    assert stock(60., 60., 1., 60.) == pytest.approx(1.5)
    assert stock(120., 60., 1., 60.) == pytest.approx(1.25)
    assert stock(120., 60., 1., 180.) == pytest.approx(1.75)
    assert stock(60., 60., -1., 60.) == pytest.approx(.75)
    with pytest.raises(ValueError):
        stock(60., 0., 1., 60.)


def test_studies_have_equal_weight_and_supported_gain_is_shrunk():
    measured = {s:[(60., 1.)] for s in ('A','B','C')}
    measured['noise']=[(60., -1.)]*100
    fit = fit_amplitude(measured,60.,60.)
    assert fit['supported_studies']==3
    assert fit['log2_synthesis']==pytest.approx(.75)
    assert fit_amplitude({'A':[(60.,1.)], 'B':[(60.,1.)]},60.,60.)['log2_synthesis']==0.


def test_flat_and_opposing_studies_cannot_force_a_signed_response():
    studies={k:[(60.,v)] for k,v in [('a',0.),('b',0.),('c',1.),('d',-1.)]}
    assert fit_amplitude(studies,60.,60.)['log2_synthesis']==0.
