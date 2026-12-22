import numpy as np
import pytest

from scripts.systems_conservation_issue import source, guard
from vhcell.systems_conservation import AT


def test_exclude_high_dose_and_validate_labels():
    genes = np.array(['a','b'])
    x = np.arange(56,dtype=float).reshape(2,4,7)
    x[:,3,5] = np.nan
    record = dict(genes=genes,doses=np.array([.1,.5,1.,10.]),minutes=AT,
                  measured=np.isfinite(x[0]),y=x,strict=x.copy())
    y,strict = source(record,genes)
    np.testing.assert_array_equal(y,x[:,:3])
    np.testing.assert_array_equal(strict,y)
    with pytest.raises(ValueError):
        source(record,genes[::-1])
    record['measured'][3,5] = True
    with pytest.raises(ValueError):
        source(record,genes)


def test_deny_unapproved_arrays_and_assessment_paths():
    allowed = '/Volumes/EXTERNAL_USB/unit-test/issued/reference.npz'
    audit = guard([allowed])
    audit('open',(allowed,))
    for path in ('/Volumes/EXTERNAL_USB/a.json','/tmp/score_only/sample.npz',
                 '/tmp/other.npz','/Users/other/results/systems.json'):
        with pytest.raises(PermissionError):
            audit('open',(path,))
