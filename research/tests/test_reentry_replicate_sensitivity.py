from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_independent_reference_removes_shared_baseline_effect():
    from reentry_replicate_sensitivity import relative_to

    # Invariant genes fix every library size factor to one. The first gene
    # departs from baseline in opposite directions solely due to its Q value.
    q = np.array([[7., 31.], [15., 15.], [15., 15.], [15., 15.]])
    measurement = np.full((4, 2), 15.)
    np.testing.assert_allclose(relative_to(q[:, [0]], measurement)[0], [1., 1.])
    np.testing.assert_allclose(relative_to(q[:, [1]], measurement)[0], [-1., -1.])
    np.testing.assert_allclose(relative_to(q[:, [0]], 3 * measurement),
                               relative_to(q[:, [0]], measurement))


def test_gu_gene_median_keeps_biological_replicates_separate():
    from reentry_replicate_sensitivity import gu_profiles

    # Columns are deliberately scrambled. One missing probe value at the
    # first biological replicate must be filled only by its other probe.
    titles = [f"Human WI-38 fibroblasts, Serum treatment, {h}hr, replicate {r}"
              for r, h in [(2, 1), (1, 2), (3, 2), (2, 2), (1, 1), (3, 1)]]
    probes = [["A", "20", "2", "300", "40", "null", "100"],
              ["B", "24", "4", "400", "60", "1", "200"]]
    times, genes = gu_profiles(titles, probes, {"A": "G", "B": "G"})["WI-38_Serum"]
    np.testing.assert_array_equal(times, [1., 2.])
    np.testing.assert_allclose(genes["G"], [[1., 3.], [22., 50.], [150., 350.]])
