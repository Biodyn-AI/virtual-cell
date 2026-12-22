import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fitness_clone_transfer import reference_weights, pilot_panel, error_weight


def test_exact_reference_mixture_is_recovered():
    controls=np.array([[0,1,1,0,2],[1,0,1,1,0],[0,0,0,1,1]],float)
    expected=np.array([.2,.3,.5]); assert reference_weights(controls,expected@controls)==pytest.approx(expected,abs=1e-4)


def test_pilot_reproducible_after_gene_permutation():
    rng=np.random.default_rng(515);genes=np.asarray([f'G{i}' for i in range(120)]);inputs=rng.normal(size=(3,120));order=rng.permutation(len(genes))
    chosen=pilot_panel(genes,inputs);alt=pilot_panel(genes[order],inputs[:,order]);assert len(chosen)==64
    assert set(genes[chosen])==set(genes[order][alt])


def test_residual_weight_is_bounded():
    np.testing.assert_allclose(error_weight(np.ones(6),np.arange(6)),1.)
    np.testing.assert_allclose(error_weight(np.arange(6),.2*np.arange(6)),.2)
