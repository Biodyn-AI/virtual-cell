from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_dynamics_data import visits, partition, hct_pairs
from repeat_dynamics_model import clock_probability


def test_sister_future_and_target_followup_do_not_leak_into_query():
    # Physical sisters; at attained age 8 both remain undivided.
    p = np.array([[20, 1, 13, 1]], float)
    a = visits(p)
    b = visits(np.array([[23, 1, 15, 1]], float))
    np.testing.assert_array_equal(a[0][0], b[0][0])
    assert np.isnan(a[0][0, 1])
    assert (
        visits(np.array([[9, 0, 13, 1]], float))[1][0]
        != visits(np.array([[9, 0, 13, 1]], float))[1][0]
    )


def test_reconstructed_duplicate_terminal_paths_are_single_physical_sister_pair():
    ids = np.array([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 2, 2], [1, 1, 3, 3, 3, 3]])
    events = np.array([[0, 1, 0, 1, 0, 0], [0, 1, 0, 1, 0, 0], [0, 1, 0, 0, 0, 0]])
    records = hct_pairs(ids, events)
    assert len(records) == 2
    assert records[0][3:] == [1.0, 1, 2.0, 0]


def test_independent_sisters_reduce_to_the_same_age_survival_probability():
    cdf = lambda t: 1 - np.exp(-np.asarray(t) / 18)
    a = np.array([8.0, 16.0, 24.0])
    s = np.array([np.nan, 14.0, 8.0])
    np.testing.assert_allclose(
        clock_probability(cdf, a, s, 0), 1 - np.exp(-6 / 18), atol=1e-8
    )
    ranks1 = partition("t", np.array(["A", "B", "B", "C", "D", "E", "F", "G", "H"]))
    assert ranks1[1] == ranks1[2]
