from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_adherent_isozyme import fit_effect

def test_directional_enzyme_share_recovers_residual_effect_and_preserves_gene_offsets():
    fraction=np.array([[0.,.9],[.5,.4],[1.,.1]])
    x=fraction[None,:,:]
    y=np.array([5.,-12.])[None,:]-2*fraction
    q=np.array([[[1.,0.]]])
    weights,delta=fit_effect(x,y,q)
    assert np.allclose(weights,[2.])
    assert np.allclose(delta,-2*(q[0]-fraction.mean(0)))
    opposite,_=fit_effect(x,-y,q)
    assert np.allclose(opposite,0)
