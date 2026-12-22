from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from neural_pilot_precision import reliability_by_gene


def test_reliability_responds_to_repeated_target_specific_signal():
    # Match marginal pilot size while preserving versus reversing the identity contrasts.
    signal=np.array([-2.,-1.,1.,2.])
    pilot=np.column_stack([signal,signal,-signal,-signal])
    peer=pilot*np.array([1.,1.,-1.,-1.])
    got=reliability_by_gene(np.stack((pilot,peer)),np.array(['A','B','C','D']),1)
    np.testing.assert_array_equal(got,[1,1,0,0])


def test_reordering_targets_and_genes_preserves_weights():
    r=np.random.default_rng(42)
    pilots=r.normal(size=(2,6,9));genes=np.array(list('ABCDEFGHI'))
    base=reliability_by_gene(pilots,genes,3)
    idx=r.permutation(len(genes))
    got=reliability_by_gene(pilots[:,::-1][:,:,idx],genes[idx],3)
    np.testing.assert_allclose(base[idx],got)
