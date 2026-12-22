import numpy as np
from scripts.repeat_live_division import make_panel, feature_names


def test_native_history_keeps_prior_features_and_does_not_consult_next_frame():
    cells = [(t, t, 3.*t, 4.*t, 20.*(t+1), 2.) for t in range(17)]
    links = [(t, t+1) for t in range(16)]
    def query(points, graph, expand=True):
        return make_panel(points, graph, 4, 16, 200, 200, -1, expanded=expand)[0]
    original = query(cells, links, False)
    richer = query(cells, links)
    prefix = query(cells[:9], links[:8])
    np.testing.assert_array_equal(prefix['x'], richer['x'])
    np.testing.assert_array_equal(original['x'], richer['x'][:len(feature_names)])
    assert richer['status'] == 0 and prefix['status'] == -1
    assert np.isclose(richer['x'][len(feature_names)], np.log(9/8))


def test_sister_measurements_require_a_current_sibling():
    cells = [(t, t, 3., 4., 20., 2.) for t in range(11)] + [
        (t, 30+t, 3., 4., 60., 4.) for t in range(1,11)]
    links = [(t,t+1) for t in range(10)] + [(0,31)] + [(30+t,31+t) for t in range(1,10)]
    panel = make_panel(cells,links,2,10,200,200,-1,expanded=True)
    by_id = {row['key']: row for row in panel}
    assert by_id[5]['x'][5] == 1
    np.testing.assert_allclose(by_id[5]['x'][-2:], [-np.log(3), -np.log(2)])
    np.testing.assert_allclose(by_id[35]['x'][-2:], [np.log(3), np.log(2)])


def test_adaptation_weights_depend_only_on_pilot_positive_count():
    from scripts.repeat_live_clock_predict import stabilise
    probabilities = np.array([0., .4, 1.])
    np.testing.assert_allclose(stabilise(probabilities, .1, 0), [.1, .1, .1])
    np.testing.assert_allclose(stabilise(probabilities, .1, 650), [.05, .25, .55])
    np.testing.assert_allclose(stabilise(probabilities, .1, 650*9), [.01, .37, .91])


def test_paired_field_decomposition_recovers_exact_loss_even_for_no_events():
    from scripts.repeat_live_clock_audit import terms
    p = np.array([[.2, .5], [.8, .5], [.4, .5]])
    for y in (np.array([0., 1., 1.]), np.zeros(3)):
        bias, spread, association, noise = terms(p,y)
        np.testing.assert_allclose(bias+spread+association+noise, ((p-y[:,None])**2).mean(axis=0))
        assert spread[1] == association[1] == 0.
