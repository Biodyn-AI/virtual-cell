from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import sparse

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_phase_mass_uses_non_outcomes_but_target_concentrations_keep_target_counts():
    from freeze_riken_boston_phase import phase_sums
    counts=sparse.csr_matrix([[3,0,10,1],[2,7,0,2],[5,3,2,8]])
    counts_by_phase,background,total,cells=phase_sums(counts,np.array([0,0,1,2]),[False,True,True])
    assert counts_by_phase[0].tolist()==[3,10,1]
    assert background.tolist()==[17,2,10]
    assert total.tolist()==[20,12,11] and cells.tolist()==[2,1,1]


def test_cross_study_mixture_is_invariant_to_total_cell_mass_and_uses_phase_specific_concentrations():
    from score_riken_boston_phase import mixture_shift
    q=[1.,4.,3.]
    assert mixture_shift(q,[20,10,10],[5,15,20])==pytest.approx(np.log2(125/90))
    assert mixture_shift(q,[20,10,10],[40,20,20])==pytest.approx(0.)


def test_untreated_egf_culture_can_have_no_measurable_rna_in_one_phase():
    from score_riken_benary_phase import predicted_shift
    assert predicted_shift([1,3,9],[10,0,0],[10,10,0])==pytest.approx(1.)
    with pytest.raises(ValueError):
        predicted_shift([1,3,9],[0,0,0],[10,10,0])
