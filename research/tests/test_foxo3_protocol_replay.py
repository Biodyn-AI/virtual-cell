from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_foxo3_protocol_replay import compare


def test_protocol_comparison_uses_assay_clock_and_same_gene_denominator():
    forecast={'FOXO3':{'matched_pbs':[1.,1.,2.,4.],'own_t0':[1.,1.,1.,1.]},
              'A':{'matched_pbs':[1.,1.,1.,.5],'own_t0':[1.,1.,1.,1.]}}
    signed=compare(forecast,['A','FOXO3'],[0,120],{'A':[0.,-1.],'FOXO3':[0.,1.]},'matched_pbs')
    assert signed['mae']==pytest.approx(.5)
    assert signed['foxo3_mae']==1.
