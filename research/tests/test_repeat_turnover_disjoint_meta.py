import numpy as np
import pytest

from repeat_turnover_disjoint_meta import select_donor


def test_source_selection_excludes_even_receiver_genes_with_missing_late_observations():
    ids = np.array(['G0','G1','G2','G3'])
    donor = np.array([.5,.4,.7,np.nan])
    # G1 belongs to the receiver's registered issue panel even if its late value is absent.
    np.testing.assert_equal(select_donor(ids, donor, ['G1','G4']), [True, False, True, False])
    with pytest.raises(ValueError):
        select_donor(ids, donor, ['G1','G1'])
