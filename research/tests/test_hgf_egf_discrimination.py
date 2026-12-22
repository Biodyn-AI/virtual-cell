from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from review_hgf_egf_discrimination import direct_contrast


def test_ligand_discrimination_never_uses_a_vehicle_sample():
    row=direct_contrast([3.,9.],[1.,5.],.8,.3)
    assert row['observed_log2']==pytest.approx(1.)
    assert row['predicted_log2']==pytest.approx(.5)
    assert row['model_error']==pytest.approx(.5) and row['equal_ligands_error']==pytest.approx(1.)
    assert direct_contrast([.5,2.],[3.,5.],.1,.2) is None
