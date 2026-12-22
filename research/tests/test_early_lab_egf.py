from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fit_early_lab_egf import kernel, donor_points, fit


def test_pulse_ends_and_retains_existing_stock():
    curve = kernel(60, np.array([0,60,120,180]))
    np.testing.assert_allclose(curve[:,0], [0,.5,.25,.125])
    np.testing.assert_allclose(curve@np.ones(3), [0,.5,.75,.875])


def test_held_laboratory_cannot_affect_fit_and_laboratories_have_equal_weight():
    def sample(lab, observations):
        return dict(lab=lab, times=[60], observed={"A":observations})
    cohorts = {"held":sample("x",[100]), "one":sample("y",[.1]), "two":sample("z",[.2]), "three":sample("z",[.3])}
    t,y,weights = donor_points(cohorts,"x","A")
    np.testing.assert_allclose(y,[.1,.2,.3])
    np.testing.assert_allclose(weights,[.5,.25,.25])
    first=fit(60,t,y,weights,.5)
    cohorts["held"]["observed"]["A"] = [-100]
    np.testing.assert_allclose(first, fit(60,*donor_points(cohorts,"x","A"),.5))
    np.testing.assert_allclose(fit(60,[],[],[],.5),[1,1,1])
