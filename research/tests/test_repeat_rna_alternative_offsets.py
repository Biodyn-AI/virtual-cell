import numpy as np
from scripts.repeat_rna_alternative_offsets import starting_values

def test_registered_carry_and_ordinary_recent_over_initial_continue_rises_and_declines():
    x=np.zeros((3,16))
    x[:,0]=[0.4,0.2,0.02]
    x[:,1]=[0.2,0.3,0.8]
    x[:,2]=np.log(x[:,1]/x[:,0])
    np.testing.assert_equal(starting_values(x,"carry"),x[:,1])
    np.testing.assert_allclose(starting_values(x,"ordinary"),[0.1,0.45,1.0])


def test_paired_contrast_uses_lower_error_as_positive_on_same_genes():
    from scripts.repeat_rna_alternative_offset_scores import contrasts

    point=np.array([[.4,.31,.33,.28],[.5,.4,.45,.39],[.45,.42,.41,.38]])
    samples=np.repeat(point[None,:,:],3,axis=0)
    result=contrasts(point,samples)
    np.testing.assert_allclose(result["ridge"]["contrasts"]["physical_vs_carry"]["gain"],.03)
    np.testing.assert_allclose(result["tabdpt_mean"]["contrasts"]["ordinary_vs_direct"]["interval"],[.05,.05])
