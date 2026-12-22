from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from metabolic_lactate_isotope import isotope_fractions, decarboxylate, mix, fit_share, simplex


def test_carbon_count_removal_conserves_probability_and_expected_labels():
    source=np.eye(5)
    after=decarboxylate(source)
    np.testing.assert_allclose(after.sum(1),1)
    np.testing.assert_allclose(after@np.arange(4),.75*np.arange(5))
    np.testing.assert_allclose(after[:,3],[0,0,0,.25,1])
    product=mix(after,.2)
    np.testing.assert_allclose(product[:,3],[0,0,0,.05,.2])
    assert abs(fit_share(after,product)-.2)<1e-10


def test_measurement_fraction_scale_and_projection():
    raw=np.array([[30.,40.,20.,10.],[.3,.4,.2,.1],[-.2,60,30,10.2],[0,1,1,1],[0,np.nan,0,0]])
    v=isotope_fractions(raw)
    np.testing.assert_allclose(v[0],v[1])
    assert np.isfinite(v[2]).all() and np.isnan(v[3:]).all()
    np.testing.assert_allclose(simplex(np.array([[-.1,.2,.4,.5]])),[[0,.1666666667,.3666666667,.4666666667]])
