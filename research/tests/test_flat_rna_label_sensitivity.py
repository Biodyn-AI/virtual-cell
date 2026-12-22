from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_flat_rna_labels import paired_omissions
from fit_flat_rna_precursor import EARLY, forced_mature


def test_omitted_labels_pair_forcing_and_stock_within_the_same_reduction():
    baseline = .009
    stimulus = np.log2([1.,2.,3.,1.9,1.7,1.2,1.1])
    mature = np.log2(forced_mature(EARLY,2**stimulus,baseline*2))
    response = paired_omissions({'A':stimulus,'B':stimulus,'C':np.zeros(7)},
                                {'A':mature,'B':mature,'C':np.zeros(7)},baseline)
    assert response['eligible_across_all_omissions'] is False
    assert response['eligible_omissions']==['A','B']
    with pytest.raises(ValueError):
        paired_omissions({'A':stimulus},{'B':mature},baseline)
