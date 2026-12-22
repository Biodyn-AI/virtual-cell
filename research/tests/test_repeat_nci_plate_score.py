"""Paired uncertainty must retain unordered-pair weights and reselect the rival."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from scripts import repeat_nci_plate_score as score


def test_pairs_and_nominee():
    x = np.arange(10.)
    methods = dict(plate_direct=x, plate_adaptive=x+4, third=x+2.25)
    bank = score.expand(methods)
    assert len(bank) == 12 and 'plate_direct+plate_adaptive' not in bank
    np.testing.assert_array_equal(bank['plate_mean'], x+2.)
    np.testing.assert_array_equal(bank['25:plate_direct+plate_adaptive'], x+3.)
    np.testing.assert_array_equal(bank['75:plate_direct+plate_adaptive'], x+1.)
    with pytest.raises(ValueError):
        score.expand(dict(**methods, plate_mean=x))


def test_balancing_controls_and_selection():
    rows = pd.DataFrame(dict(pair=['1','2','2','2'], line=['X','Y','Z','Z'], date=['d','d','e','f']))
    bank = dict(a=np.array([9.,1.,1.,1.]), b=np.array([2.,9.,9.,9.]), plate_mean=np.full(4,4.))
    out = score.compare(rows,bank,np.zeros(4),draws=512)
    obs = out['field']
    assert obs['winner']=='a' and obs['rank']==1
    assert obs['gain']==pytest.approx(1.) and obs['percent']==pytest.approx(20.)
    assert obs['interval97_5'][1] < out['fixed']['a']['interval97_5'][1]
    obs = score.compare(rows,bank,np.zeros(4),draws=512,equal_wells=True)['field']
    assert obs['rank']==2 and obs['rival_loss']==pytest.approx(3.)
    with pytest.raises(ValueError):
        score.compare(rows,bank,np.full(4,np.nan),draws=512)
