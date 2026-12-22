from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from review_osm_protein_renewal import renew


def test_protein_renewal_carries_prepared_stock_with_absolute_birth_forcing():
    assert np.allclose(renew(60, [0,60,120],[1,1,1],2),[2,1.5,1.25])
    assert np.allclose(renew(60, [0,60,120],[2,2,2],1),[1,1.5,1.75])
