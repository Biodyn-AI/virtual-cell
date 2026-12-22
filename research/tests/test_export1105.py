import numpy as np
import pytest
from scripts.export1105 import training_rows


def test_keep_original_rows_and_only_complete_additions():
    panel = np.array([[1.,2.,3.,4.],[1.,2.,3.,4.],[1.,2.,3.,np.nan],[5.,7.,6.,8.]])
    np.testing.assert_equal(training_rows(panel,2),[0,1,3])
    with pytest.raises(ValueError):
        training_rows(panel,3)
    with pytest.raises(ValueError):
        training_rows(panel[:3],2)
