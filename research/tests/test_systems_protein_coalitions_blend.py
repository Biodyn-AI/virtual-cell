"""Small explicit mixtures for the post hoc 1031 bound."""
import numpy as np
import pytest

from scripts import systems_protein_coalitions_blend as blend
from scripts.five_expected_rank import field


def test_interpolating_the_old_leader_and_each_original_forecast():
    rng = np.random.default_rng(1031)
    names, spec = field(list("abcdem"))
    errors = rng.normal(size=(8, 6, 11))
    predictions = np.stack([w*errors[:,int(i)] + (1-w)*errors[:,int(j)]
                            for i,j,w in spec], axis=1)
    panel = np.mean(predictions**2, axis=2)
    for winner in ("a", "c+e", "25:a+d", "75:b+c"):
        index = names.index(winner)
        loss, distance = blend.partners(panel, spec, 5, index)
        actual = np.column_stack((predictions[:,:5], predictions[:,index:index+1]))
        np.testing.assert_allclose(loss, np.mean(actual**2, axis=2))
        np.testing.assert_allclose(distance, np.mean((actual-errors[:,5:])**2, axis=2))


def test_optimum_beats_any_fixed_blend_on_each_draw():
    rng = np.random.default_rng(827)
    predictions = rng.normal(size=(5, 6, 19))
    first, others = predictions[:,:1], predictions[:,1:]
    reference = np.mean(others**2, axis=2)
    distance = np.mean((others-first)**2, axis=2)
    draws = rng.multinomial(5, np.ones(5)/5, size=17)/5
    weights, best = blend.optimum(draws @ np.mean(first**2,axis=2),
                                  draws @ reference, draws @ distance)
    for i, counts in enumerate(draws):
        exact = [np.mean((a*first+(1-a)*others)**2, axis=2) for a in np.linspace(0,1,101)]
        grid = np.min([counts @ values for values in exact], axis=0)
        assert np.all(best[i] <= grid+1e-14)
        answer = weights[i,:,None]*first+(1-weights[i,:,None])*others
        np.testing.assert_allclose(best[i], counts @ np.mean(answer**2, axis=2))


def test_endpoints_and_nonphysical_distance():
    weights, best = blend.optimum(np.array([1.]), np.array([4.,1.,.25]), np.array([1.,0.,.25]))
    np.testing.assert_array_equal(weights, [1.,0.,0.])
    np.testing.assert_array_equal(best, [1.,1.,.25])
    with pytest.raises(ValueError):
        blend.optimum(np.array([1.]), np.array([1.]), np.array([-.01]))


def test_all_omissions_and_draws_reselect_the_old_field(monkeypatch):
    from scripts import systems_protein_ceiling_run as schedule

    monkeypatch.setattr(schedule, "DRAWS", (1024, 2048))
    _, spec = field(list("abc"))
    rng = np.random.default_rng(551)
    errors = rng.normal(size=(6, 3, 5))
    forecasts = np.stack([w*errors[:,int(i)] + (1-w)*errors[:,int(j)]
                          for i,j,w in spec], axis=1)
    panel = np.mean(forecasts**2, axis=2)
    indices = np.flatnonzero(spec[:,1]<2)
    means = panel[:,indices].mean(0)
    leader = indices[means.argmin()]
    expected = {"rival": means.min(), "absolute": {}}
    def naive(augmented, counts):
        return (counts @ augmented[:,:-1] / len(panel)).min(1)
    def leader_ceiling(probabilities):
        # Reconstruct the prediction errors in full and then fit the weight.
        earlier = forecasts[:,leader]
        diff = errors[:,2]-earlier
        cross = probabilities @ np.mean(diff*earlier, axis=1)
        norm = probabilities @ np.mean(diff**2, axis=1)
        weights = np.clip(-cross/norm,0.,1.)
        actual = np.mean((earlier+weights[:,None,None]*diff)**2, axis=2)
        return np.sum(probabilities*actual, axis=1)
    draws = {}
    for size in schedule.DRAWS:
        prob = schedule.counts(6,0,size)/6
        rival = (prob @ panel[:,indices]).min(1)
        expected['absolute'][str(size)] = schedule.intervals(rival-prob @ panel[:,2])
        draws[size] = schedule.intervals(rival-leader_ceiling(prob))
    checked = blend.evaluate(panel, spec, 2, leader, indices, schedule, naive, 0, expected)
    for size in draws:
        for key,bounds in draws[size].items():
            np.testing.assert_allclose(checked['leader']['schedules'][size]['absolute'][key], bounds, atol=1e-14)
    prob = (1-np.eye(6))/5
    worst = (100*(1-leader_ceiling(prob)/(prob @ panel[:,indices]).min(1))).min()
    np.testing.assert_allclose(checked['leader']['min_omit_pct'], worst, atol=1e-12)
