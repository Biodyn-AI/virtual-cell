from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_culture_retention_is_learned_on_the_other_replicates():
    from withdrawal_a549 import cross_fraction
    starting=np.array([[1.,2.],[-3.,1.]])
    outcome=.5*starting[:,::-1]
    assert cross_fraction(starting,outcome)==.5


def test_same_line_coefficient_fit_is_invariant_to_duplicating_time_series_rows():
    from withdrawal_a549 import same_line_fit
    fitted=same_line_fit(np.array([[.2,.8]]), [1.,4.], [.8], [2.])
    repeated=same_line_fit(np.array([[.2,.8,.2,.8]]), [1.,4.,1.,4.], [.8], [2.])
    assert fitted==pytest.approx(repeated)
