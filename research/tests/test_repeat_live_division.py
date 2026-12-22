import numpy as np
from scripts.repeat_live_division import make_panel, feature_names


def test_identical_early_measurements_ignore_late_division_and_unrelated_appearance():
    # One cell through hour 2.5. After that it either divides, persists or leaves the field.
    spots = [(n, n, 5., 8., 50., 1.5) for n in range(9)]
    edges = [(n, n + 1) for n in range(8)]
    def forecast(observations, links):
        return make_panel(observations, links, 2, 8, 100, 100, -1)[0]
    stable = forecast(spots, edges)
    divided = forecast(spots + [(6, 9, 15., 8., 220., 2.)], edges + [(5, 9)])
    lost = forecast(spots[:6], edges[:5])
    assert stable["issue"] == divided["issue"] == lost["issue"] == 2
    for later in (divided, lost):
        np.testing.assert_array_equal(stable["x"], later["x"])
    assert stable["status"] == 0
    assert divided["status"] == 2  # two half-hour steps after the forecast
    assert lost["status"] == -1


def test_birth_requires_two_adjacent_links_and_resets_the_observed_track_age():
    cells = [(n, n, 50., 75., 50., 1.) for n in range(12)]
    cells += [(3, 21, 100., 120., 40., 1.)]
    edges = [(n, n + 1) for n in range(11)] + [(2, 21)]
    rows = make_panel(cells, edges, 2, 11, 200, 200, 0)
    assert len(rows) == 1
    assert rows[0]["issue"] == 3.5
    assert rows[0]["x"][feature_names.index("age")] == 2.
    assert rows[0]["x"][feature_names.index("known_birth")] == 1.
    # A merger does not qualify as a confirmed division.
    cells.append((2, 22, 80., 80., 50., 1.))
    rows = make_panel(cells, edges + [(22, 21)], 2, 11, 200, 200, 0)
    assert rows[-1]["x"][feature_names.index("known_birth")] == 0.


def test_phase_hazards_compose_without_double_counting_the_first_interval():
    from scripts.repeat_live_division_predict import combine_risks, evidence_factor
    np.testing.assert_allclose(combine_risks(np.array([.4]), np.array([.2])), [.52])
    # Zero measured splits at tiny count is weak evidence. Large fields contribute more.
    factor = evidence_factor(np.array([0., 0.]), np.array([2., 100.]), .04)
    assert 0 < factor[1] < factor[0] < 1


def test_strong_rival_is_reselected_with_the_same_sample_of_physical_fields():
    from scripts.repeat_live_division_score import contrast
    loss = np.array([[.2, .4, .1],[.2, .1, .4]])
    report = contrast(loss, ['candidate','a','b'], 'candidate', 1000)
    assert abs(report['gain'] - .05) < 1e-10
    np.testing.assert_allclose(report['interval'], [-.1, .05])


def test_serial_bound_contains_exact_reselected_distribution_tails():
    from itertools import product
    from scripts.repeat_live_division_score import certified_interval
    values = np.array([[.2, .4], [.3,.1], [.25,.24], [.19,.14]])
    draws = np.array(list(product(range(len(values)),repeat=len(values))))
    distribution = np.min(values[draws].mean(axis=1),axis=1)
    lo, hi = certified_interval(values, .05)
    assert np.mean(distribution < lo - 1e-14) <= .025
    assert np.mean(distribution > hi + 1e-14) <= .025
