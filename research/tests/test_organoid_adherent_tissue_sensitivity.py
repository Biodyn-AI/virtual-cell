import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from organoid_adherent_tissue_sensitivity import compare, compositions, donor_tissues


def test_equal_tissues_and_omissions_reselect_the_strongest_rival():
    tissues = np.array(['B', 'A', 'A', 'A'])
    names = ['anchored_433', 'static_433', 'offset_trplet', 'affine40_clean_trplet']
    errors = np.array([[1, 2, 2, 2], [4, 1, 1, 1], [1, 3, 3, 3], [3, 2, 2, 2]])
    weights = compositions(tissues)
    np.testing.assert_allclose(weights['equal_tissues'], [.5, 1 / 6, 1 / 6, 1 / 6])
    assert compare(names, errors, weights['donor_weighted'])['anchor_rank'] == 1
    omitted = compare(names, errors, weights['omit B'])
    assert omitted['anchor_rank'] == 2
    assert omitted['strongest_rival'] == 'static_433'
    assert omitted['gain_over_rival'] == -1
    assert omitted['best_adapted_trplet'] == 'affine40_clean_trplet'
    assert omitted['gain_over_adapted_trplet'] == 0


def test_donor_tissues_join_screen_ids_and_reject_duplicate_donors():
    rows = [dict(ScreenID='s2', PatientID='p2', tissue='B', primary='True'),
            dict(ScreenID='s1', PatientID='p1', tissue='A', primary='True')]
    assert donor_tissues(rows, ['s1', 's2']).tolist() == ['A', 'B']
    rows[0]['PatientID'] = 'p1'
    with pytest.raises(ValueError, match='donor'):
        donor_tissues(rows, ['s1', 's2'])
