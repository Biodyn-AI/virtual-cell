from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_condition_ratio_uses_each_conditions_own_total_akt():
    from forecast_hillis_alpelisib_akt import site_ratios
    v={'known_S473_AKT':[2.,4.],'undetermined_mono_AKT':[1.,1.],'total_AKT':[8.,8.]}
    d={'known_S473_AKT':[1.,2.],'undetermined_mono_AKT':[1.,1.],'total_AKT':[4.,16.]}
    r=site_ratios(v,d)
    assert r['certain']==pytest.approx([1.,.25])
    assert r['including_mono']==pytest.approx([4/3,.3])


def test_measurement_ratios_and_crossed_replicate_envelope_use_primary_totals():
    from score_hillis_alpelisib_akt import measurements
    values=measurements(100.,0.,1.,[20.,40.],[60.,80.])
    assert values['vehicle']==pytest.approx([.8,.6]) and values['drug']==pytest.approx([.4,.2])
    assert values['ratio']==pytest.approx(3/7)
    assert values['unpaired_envelope']==pytest.approx([.25,2/3])
    with pytest.raises(ValueError): measurements(100.,0.,1.,[100.],[50.])


def test_detect_distinct_colored_points_even_at_equal_height():
    from score_hillis_alpelisib_akt import points
    import numpy as np
    a=np.full((40,50,3),255,dtype=np.uint8)
    a[11:18,5:12]=[150,60,90];a[11:18,30:37]=[150,60,90]
    found=points(a,(0,50,0,40),20)
    assert [(int(v[0]),int(v[1])) for v in found]==[(8,14),(33,14)]
