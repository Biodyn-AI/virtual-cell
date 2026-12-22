from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from forecast_hif_oxygen_rna import sequential


def test_constant_step_recovers_exact_synthesis_and_carries_first_stock():
    y1=1+.5*(1-2**-3)
    y2=y1*2**-21+(1+1.2)*(1-2**-21)
    gains,fold=sequential(60,np.log2([[y1]*3,[y2]*3]))
    assert np.allclose(gains,[.5,1.2])
    assert np.allclose(fold,np.log2([y1,y2]))
