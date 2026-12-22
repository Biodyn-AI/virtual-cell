from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_anchoring_pins_early_risk_and_preserves_relative_odds():
    from phase_exit_across_lines import anchor
    p=anchor([.5,.25,.1],.2)
    assert p[0]==pytest.approx(.2)
    assert (p[1]/(1-p[1]))/(p[0]/(1-p[0]))==pytest.approx(1/3)


def test_empirical_curve_excludes_held_cell_line():
    from phase_exit_across_lines import peers
    rows={k:np.array(v) for k,v in dict(A=[[.1,.2]],B=[[.4,.3],[.2,.1]],C=[[.8,.6]]).items()}
    assert peers(rows,'A')==pytest.approx([.55,.4])
    rows['A'][:]=1.
    assert peers(rows,'A')==pytest.approx([.55,.4])


def test_public_phase_curve_excludes_the_queried_line_and_calibrates_before_interpolation():
    from phase_exit_across_lines import phase_forecast
    donors={'A':np.array([[.9]*11]),'B':np.array([[.2,.4]+[.5]*9])}
    assert phase_forecast(donors,'A',.5)['exit_probability']==pytest.approx(.3)
    assert phase_forecast(donors,'A',0.,.15)['exit_probability']==pytest.approx(.15)
    with pytest.raises(ValueError):
        phase_forecast(donors,'A',15.)
