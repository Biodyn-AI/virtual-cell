from itertools import combinations
import numpy as np
from scripts import systems_protein_ceiling_run as run


def test_rosters_restore_every_single_including_previous_nominee():
    labels = run.read(run.checked(run.old.ROOT / 'losses.json', run.PIN855))['labels']
    banks, names, _, _ = run.banks(labels)
    assert len(names) == 236215
    assert {k: len(v) for k, v in banks.items()} == {
        'full': 397, 'references': 69, 'earlier': 371, 'earlier_references': 43}
    assert set(banks['references']) - set(banks['earlier_references']) == set(range(371, 397))
    assert labels[396] == 'regret_joint'
    assert list(banks['full']) == list(range(397))


def test_all_objectives_and_pair_complements():
    subsets = list(run.objectives('references'))
    assert len(subsets) == 37
    assert len(list(run.objectives('earlier'))) == 22
    assert len(set(subsets)) == 37
    for pair in combinations(range(6), 2):
        assert pair in subsets
        assert tuple(i for i in range(6) if i not in pair) in subsets


def test_reselection_at_every_omission_and_draw():
    x = np.array([[.4, .1, .2], [.1, .4, .2], [.2, .5, .25]])
    def naive(augmented, counts):
        assert augmented.shape == (3, 4)
        return (counts @ augmented[:, :-1]).min(1) / 3
    best, omitted, roster, draws = run.rivals(x, 2, naive, (51,))
    assert best == x.mean(0).min()
    omitted_direct = np.stack([np.delete(x, k, 0).mean(0) for k in range(3)])
    np.testing.assert_allclose(omitted, omitted_direct.min(1))
    np.testing.assert_array_equal(roster, omitted_direct.argmin(1))
    counts = np.random.default_rng([866, 2, 51]).multinomial(3, [1/3]*3, 51)
    np.testing.assert_allclose(draws[51], (counts @ x).min(1) / 3)


def test_cohort_summary_matches_independent_draw_by_draw_scores():
    # Keep unfavorable paired draws for which the winning rival changes.
    costs = np.array([.1, .14, .2])
    omitted = np.array([.14, .18, .19])
    rivals = np.linspace(.1, .2, 151)
    counts = run.counts(3, 0, 151)
    points, percentages = run.sensitivity(costs, .15, omitted, {151: rivals}, {151: counts})
    gain = 100 * (rivals - (counts @ costs) / 3) / rivals
    np.testing.assert_allclose(percentages[151], gain, atol=1e-12)
    np.testing.assert_allclose(points['intervals'][151]['97.5'], np.quantile(gain, [.0125, .9875]))
    expected = [100 * (1 - np.delete(costs, i).mean() / v) for i, v in enumerate(omitted)]
    np.testing.assert_allclose(points['omissions'], expected)
    assert np.isclose(points['gain'], .15 - costs.mean())


def test_worst_site_combines_draws_first_and_omits_only_one_person_at_a_time():
    child = [dict(percent=1., omissions=[.9, 1.1]), dict(percent=.8, omissions=[.5, 1.8])]
    draws = [{8: np.arange(8.)}, {8: np.arange(8.)[::-1]}]
    group = run.worst((0, 1), child, draws)
    np.testing.assert_allclose(group['omissions'], [.8, .8, .5, 1.])
    np.testing.assert_allclose(group['intervals'][8]['97.5'],
                               np.quantile([0, 1, 2, 3, 3, 2, 1, 0], [.0125, .9875]))
    assert run.worst((0,), child, draws)['omissions'] == [.9, 1.1]
