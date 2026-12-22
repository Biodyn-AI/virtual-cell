import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from neural_transfer_v2_tp53 import transfer


def test_regulon_only_strengthens_concordant_reproducible_edges():
    a=np.array([[2.,-4.,3.,1.],[2.,-4.,3.,-2.],[2.,-4.,3.,-2.]])
    b=np.array([[1.,-2.,-4.,2.],[1.,-2.,-4.,2.],[1.,-2.,-4.,2.]])
    m=transfer(a,b,np.array([1.,0.,1.,1.]))
    np.testing.assert_allclose(m['consensus_regulon'],[1.,-1.,0.,0.])
