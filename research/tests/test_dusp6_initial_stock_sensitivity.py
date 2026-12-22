from pathlib import Path
import runpy

import pytest


initial_free = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                  'scripts/dusp6_initial_stock_sensitivity.py'))['free_concentration']


def test_stock_target_preserves_bound_protein_and_erk():
    assert initial_free(1200, 2e-12, 6e23, [0.25,0.125]) == pytest.approx(0.625)


@pytest.mark.parametrize('bound',[[1.1,0.],[-0.01,0.]])
def test_incompatible_target_or_bound_pool_is_rejected(bound):
    with pytest.raises(ValueError):
        initial_free(1200, 2e-12, 6e23, bound)
