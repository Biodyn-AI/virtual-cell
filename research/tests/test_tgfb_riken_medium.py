from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_medium_replacement_retains_receptors_and_intracellular_state():
    from simulate_tgfb_riken_medium import exchange, FRESH
    species = ("bound_EGFR", *FRESH, "m_MYC", "p_MYC")
    initial = np.arange(len(species), dtype=float)
    changed = exchange(species, initial)
    assert np.array_equal(changed[[0,-2,-1]], initial[[0,-2,-1]])
    assert [changed[species.index(g)] for g in FRESH] == list(FRESH.values())
    assert np.array_equal(initial, np.arange(len(species)))
    with pytest.raises(ValueError):
        exchange(species[:-3], initial[:-3])


def test_daily_solver_preserves_time_dependence_and_carries_the_intracellular_trajectory():
    from simulate_tgfb_riken_medium import daily_signal, FRESH
    from scipy.sparse import csr_matrix
    class Clock:
        species=(*FRESH, "inside")
        sparsity=csr_matrix((len(species),len(species)))
        def __call__(self, seconds, state):
            v=np.zeros_like(state)
            v[0]=-1e-6
            v[-1]=seconds/86400
            return v
    cell=Clock()
    initial=np.zeros(len(cell.species))
    run,exchanges=daily_signal(cell,initial,2,1e-8)
    assert run.sol(2*86400)[-1]==pytest.approx(2*86400, rel=1e-6)
    assert len(exchanges)==2 and exchanges[1]["day"]==1
    assert exchanges[1]["pre_nM"][cell.species[0]]==pytest.approx(FRESH[cell.species[0]]-.0864)
    assert run.sol(86400+.01)[0]==pytest.approx(FRESH[cell.species[0]],abs=2e-8)


def test_dose_scores_align_genes_and_use_only_measured_eligible_targets():
    from review_tgfb_riken_medium import panel_errors
    measurements={"C":{"observed":1.,"gated":-.2},"B":{"observed":-1.,"gated":-.8},"A":{"observed":2.,"gated":1.}}
    old={"A":.5,"B":0.,"C":.1};new={"B":-.5,"A":1.,"C":.9}
    scores=panel_errors(measurements,{"A","B","missing"},old,new)
    assert scores==pytest.approx({"n":2,"constant":1.5,"reduced":.6,"original_medium":1.25,"renewed_medium":.75})


def test_exhausted_metabolic_coupling_is_reported_at_the_last_common_supported_output():
    from review_tgfb_riken_medium import supported_minutes
    def arm(clocks, reserve):
        return {"audit":{"metabolic_minutes":clocks,"reserve_crossing_minutes":reserve}}
    native={"minutes":[0,720,1440,2880],"arms":{"0":arm([0,720,1440,2010],2010),"1":arm([0,720,1440,2880],None)}}
    assert supported_minutes([native])==[0,720,1440]
