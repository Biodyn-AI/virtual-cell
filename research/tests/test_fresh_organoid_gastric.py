import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fresh_organoid_gastric import fpkm_to_tpm, gate_negative_fitness


def test_normalize_before_losing_unmapped_genes():
    np.testing.assert_allclose(fpkm_to_tpm([1,1,8]),[1e5,1e5,8e5]);np.testing.assert_equal(fpkm_to_tpm([0,5]),[0,1e6])
    for invalid in ([-1,2],[0,0],[1,np.nan]):
        with pytest.raises(ValueError): fpkm_to_tpm(invalid)


def test_expression_gate_preserves_positive_effects_and_is_bounded():
    x=np.array([[-1,-1,-1,2.]])
    np.testing.assert_allclose(gate_negative_fitness(x,np.array([[0,1,9,0.]])),[[0,-.5,-.9,2.]])
    with pytest.raises(ValueError): gate_negative_fitness(x,np.ones(4))
