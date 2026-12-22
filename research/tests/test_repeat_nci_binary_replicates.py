import numpy as np

from scripts.repeat_nci_binary_replicates import plate_repeats


def test_binary_reference_uses_independent_physical_plates_and_all_native_doses():
    observed = {
        ("s1", "p1"): {1.: [-4., -2.], 2.: [3.], 3.: [5.]},
        ("s1", "p2"): {1.: [0.], 2.: [4.], 3.: [6.]},
        ("s2", "p3"): {1.: [1.], 2.: [3.], 3.: [5.]},
        ("s2", "incomplete"): {1.: [-100.]},
    }
    out = plate_repeats("curve", observed, (1., 2., 3.))
    assert out["complete_plates"] == 3 and out["total_plates"] == 4
    np.testing.assert_equal(out["all_plate_class"], 1)
    np.testing.assert_allclose(out["discordance"], 2 / 3)
    assert out["positive_plates"] == 1
    assert out["between_studies"]["pairs"] == 2
    assert out["between_studies"]["discordant"] == 1
    assert out["within_studies"]["pairs"] == 1
    assert out["within_studies"]["discordant"] == 1
    assert plate_repeats("curve", dict(reversed(list(observed.items()))), (1.,2.,3.)) == out
