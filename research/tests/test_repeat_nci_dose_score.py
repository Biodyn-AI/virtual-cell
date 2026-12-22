"""An alternative nominee and a new serial sensitivity must not affect old comparisons."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from scripts.repeat_nci_plate_score import compare


def test_new_nominee_and_protocol():
    observations = pd.DataFrame(dict(pair=['1','2','3'],line=['A','B','C'],date=['a','b','b']))
    forecasts = dict(plate_mean=np.array([9.,2.,4.]), half=np.array([8.,.5,4.]))
    original = compare(observations, forecasts, np.zeros(3), draws=128)
    new = compare(observations, forecasts, np.zeros(3), draws=128, nominee='half', protocol=231)
    assert original['alpha'] == .05/(230*231) and new['alpha'] == .05/(231*232)
    assert new['field']['winner'] == 'plate_mean' and new['field']['nominee'] == 'half'
    assert new['field']['rank'] == 1 and original['field']['rank'] == 2
    assert new['field']['gain'] == -original['field']['gain']
    np.testing.assert_allclose(new['field']['interval95'], -np.array(original['field']['interval95'])[::-1])
