"""Only earlier individual exposures on the same study may inform the plate correction."""
import io

import numpy as np
import pandas as pd
import pytest

from scripts import repeat_nci_plate as plate


def control_rows(second=''):
    return io.StringIO('SCREENER,NSC2,VALID,CONTROLVALUE,TZVALUE,PERCENTGROWTH\n'
                       f'FF,{second},Y,100,10,75\n'
                       'FF,B,Y,private,private,private\n'
                       'FF,,Y,200,30,65\n')


def test_only_controls():
    extracted = plate.references(control_rows(), np.array([0, 2]))
    np.testing.assert_array_equal(extracted, [[100., 10.], [200., 30.]])
    for ids in ([0, 1], [1], [0, 3], [0, 0], [2, 0]):
        with pytest.raises(ValueError):
            plate.references(control_rows(), np.array(ids))
    with pytest.raises(ValueError):
        plate.references(control_rows(second='B'), np.array([0, 2]))


def test_plate_level_estimates_separate_studies_and_avoid_combination_outcomes():
    mono = pd.DataFrame(dict(experiment=['a']*4+['b'], line=['X']*5, plate=['1','1','2','2','1'],
                             first=['j','k','j','k','j'], lot1=['L']*5, a=[.1]*5, au=['u']*5,
                             growth=[70.,90.,90.,100.,123.], control=[100.]*5, zero=[20.]*5))
    query = pd.DataFrame(dict(experiment=['a','a'], line=['X']*2, plate=['1','9'],
                              first=['j']*2, second=['k']*2, response=[0.,80.]))
    places = pd.DataFrame(dict(a=[.1]*2, b=[.1]*2, au=['u']*2, bu=['u']*2,
                               lot1=['L']*2, lot2=['L']*2))
    x = plate.summaries(mono, query, places)
    assert np.isfinite(x.to_numpy()).all()
    np.testing.assert_array_equal(x.plate_n, [2, 0])
    np.testing.assert_array_equal(x.plate_shift, [-7.5, 0.])
    np.testing.assert_array_equal(x.a_plate, [70.,80.])
    np.testing.assert_array_equal(x.b_plate, [90.,95.])
    np.testing.assert_array_equal(x.a_present, [1,0])
    np.testing.assert_array_equal(x.plate_reserve, [.8,.8])
    pd.testing.assert_frame_equal(x, plate.summaries(mono, query.drop(columns='response'), places))
    pd.testing.assert_frame_equal(x, plate.summaries(mono.iloc[:4], query, places))
