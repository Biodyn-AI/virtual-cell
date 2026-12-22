import numpy as np
from repeat_p21_lang_replay import mass_action


def test_repeated_reactant_and_source_reaction_have_exact_amount_jacobian():
    from scipy.sparse import csr_matrix
    # In 2A -> B, the printed reaction coefficient already includes any combinatorial factor.
    st=csr_matrix([[-2.,1.],[1.,0.]])
    rhs,jac=mass_action(st,np.array([3.,2.]),np.array([0,2]),np.array([0,2]))
    y=np.array([4.,1.])
    np.testing.assert_equal(rhs(0.,y),[-94.,48.])
    np.testing.assert_equal(jac(0.,y),[[-48.,0.],[24.,0.]])
