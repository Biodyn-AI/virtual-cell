import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_streamed_raw_subset_keeps_total_molecules_outside_panel(tmp_path):
    if not shutil.which("c++"):
        pytest.skip("C++ executable required")
    binary = tmp_path / "extract"
    source = ROOT / "scripts/competitive_expanded_reliability_extract.cpp"
    subprocess.run(["c++", "-O2", "-std=c++17", str(source), "-o", str(binary)], check=True)
    # The source's cell order differs from our independently prepared metadata list.
    (tmp_path / "cells.txt").write_text("cell2\ncell1\n")
    (tmp_path / "genes.txt").write_text("A\nB\n")
    matrix = b",cell1,cellX,cell2\nID:A:Gene-Expression,2,8,4\nID:B:Gene-Expression,0,1,2\nID:X:Gene-Expression,7,10,5\n"
    subprocess.run([str(binary), str(tmp_path)], input=matrix, check=True)
    np.testing.assert_array_equal(np.fromfile(tmp_path / "counts.u16", dtype="<u2").reshape(2, 2), [[4, 2], [2, 0]])
    np.testing.assert_array_equal(np.fromfile(tmp_path / "totals.u64", dtype="<u8"), [11, 9])


def test_each_receiving_control_belongs_to_only_one_half():
    from competitive_expanded_reliability import make_cells
    import pandas as pd

    cells = pd.DataFrame(dict(Cell_ID=["MP-c" + str(i) for i in range(90)], Batch=["l_Inlet1"] * 90,
                         Cell_Line=["x_1"] * 90, Guide_Call=["A_guide"] * 12 + ["unassigned"] * 78))
    subsets = make_cells(cells, ["A"], limit=12)
    control = subsets[subsets.target == "CONTROL"]
    assert set(control.half) == {0, 1} and len(control) == 24
    assert subsets.cell.is_unique
    assert subsets[subsets.target == "A"].half.value_counts().to_dict() == {0: 6, 1: 6}


def test_control_subtraction_honors_fold_and_matches_target_cell_composition():
    import pandas as pd
    from competitive_expanded_reliability import split_weights

    cells = pd.DataFrame({"target": ["A"] * 3 + ["CONTROL"] * 8,
                          "batch": ["pool_Inlet1"] * 11, "line": ["q_1"] * 11,
                          "donor": ["q"] * 11, "inlet_half": [1] * 11,
                          "half": [0, 0, 1] + [0] * 4 + [1] * 4})
    weights, counts = split_weights(cells, ["A"], "cell_halves")
    values = np.array([1., 3., 3.] + [1.] * 4 + [2.] * 4)
    np.testing.assert_array_equal(counts, [[2], [1]])
    np.testing.assert_allclose(weights @ values, [1., 1.])
    assert not np.any((weights.toarray()[0] < 0) & (weights.toarray()[1] < 0))


def test_centered_agreement_distinguishes_identical_mean_from_target_information():
    from competitive_expanded_reliability import agreement

    matrix = np.array([[1., 2., 8., 5.], [2., 2., 5., 5.], [1., 1., 7., 3.]])
    assert agreement(matrix, matrix)["centered"] == pytest.approx(1.)
    common = np.tile([1., 2., 7., 5.], (3, 1))
    assert agreement(matrix, common)["centered"] == 0.


def test_identical_balanced_halves_have_perfect_energy_reliability():
    from competitive_expanded_reliability import parallel_halves

    a = np.array([[1., 4., 1.], [3., 2., -2.], [2., 2., 4.]])
    assert parallel_halves(a, a)["idealized_noise_free_to_pooled_corr"] == pytest.approx(1.)


def test_depth_draws_keep_the_same_intervention_roster_and_balance_halves():
    from competitive_expanded_reliability import fixed_depth

    import pandas as pd
    names = ["A", "B", "C"]
    records = []
    values = []
    effects = np.array([[1., 3., 0., 5.], [4., 2., 1., 0.], [0., 5., 4., 2.]])
    for i, name in enumerate(names):
        for half in (0, 1):
            for cell in range(5 if name == "C" else 6):
                records.append((name, half))
                values.append(effects[i])
    report = fixed_depth(pd.DataFrame(records, columns=["target", "half"]), np.array(values),
                         depths=(2, 6), repeats=4)
    assert report["targets"] == ["A", "B"]
    assert report["score"]["2"]["mean"] == pytest.approx(1.)
    assert report["difference"]["mean"] == pytest.approx(0.)
