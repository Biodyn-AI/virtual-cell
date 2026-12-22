from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_matrix_viability_data import allocate, choose_grid


def test_pair_allocation_is_disjoint_and_balanced_and_order_invariant():
    rows = pd.DataFrame(
        [{"id": f"{n}/{i}", "pair": n} for n in "abcdefgh" for i in range(10)]
    )
    first = allocate(rows, 3, 7)
    assert first.anchor.sum() == 3 and (~first.anchor).sum() == 7
    assert set(first.loc[first.anchor, "pair"]).isdisjoint(
        first.loc[~first.anchor, "pair"]
    )
    assert first.equals(allocate(rows.sample(frac=1, random_state=5), 3, 7))
    assert first[~first.anchor].groupby("pair").size().max() == 2


def test_uses_only_three_central_positive_concentrations():
    coords = {(a, b): 10 * a + b for a in range(8) for b in range(8)}
    g = choose_grid(coords)
    assert g["center_row"] == 44
    assert [g[f"neighbor{i}"] for i in range(8)] == [33, 34, 35, 43, 45, 53, 54, 55]
    assert [g[f"a{i}"] for i in range(3)] == [3, 4, 5]


def test_truth_demands_cross_site_gate_before_any_source_access(tmp_path):
    import pytest
    from repeat_matrix_viability_data import project

    with pytest.raises(ValueError, match="Both receiving-site"):
        project(tmp_path, tmp_path, "Sanger", truth=True)
