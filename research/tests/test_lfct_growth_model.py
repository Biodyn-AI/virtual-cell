import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_known_fixed_cycle_and_residual_unknown_are_distinct():
    from lfct_growth_model import stage_hazard

    times = np.full(160, 10.)
    assert stage_hazard(times, np.array([0., 9.]), 1, True).tolist() == [0., 1.]
    # The stable branching population has more young cells. In one hour
    # the expected division fraction is exactly the population growth factor minus one.
    p = stage_hazard(times, np.array([0.]), 1, False)[0]
    assert np.isclose(p, 2**.1-1, atol=.0001)


def test_spot_counts_are_reconstructed_from_binary_division_and_other_flows():
    from lfct_growth_model import history

    f = {'hours':[0,1,2], 'counts':[2,4,3], 'spots':[[0,1,0,0],[0,2,0,0],[1,3,0,0],[1,4,0,0],
            [1,5,0,0],[1,6,0,0],[2,7,0,0],[2,8,0,0],[2,9,0,0]],
         'edges':[[1,3],[1,4],[2,5],[3,7],[4,8],[6,9]]}
    h = history(f)
    assert h['division'].tolist()==[1,0]
    assert h['entries'].tolist()==[1,0] and h['exits'].tolist()==[0,1]
    assert sorted(h['present'])==[(False,1.),(True,1.),(True,1.)]


def test_density_attenuation_and_boundary_conservation():
    from lfct_growth_model import project

    p = np.zeros((2, 20))
    p[1, 0] = .5
    initial = np.zeros((2, 20)); initial[1, 0] = 10
    free = project(initial, p, 1, [1,2], 1, 0, 0, 0)
    damped = project(initial, p, 1, [1,2], 1, 4, 0, 0)
    assert np.allclose(free, [15,20])
    assert damped[1] < free[1] and damped[0]==free[0]
    stable = project(initial, p*0, 1, [1,2], 1, 0, .2, 2)
    assert np.allclose(stable, [10,10])


def test_density_estimate_is_positive_only_when_divisions_fall_per_cell():
    from lfct_growth_model import fit

    probs = np.full(200, .1)
    falling = [(-.5, probs, 40), (0, probs, 20), (.5, probs, 10)]
    flat = [(-.5, probs, 20), (0, probs, 20), (.5, probs, 20)]
    _, falling_slope = fit([falling])
    _, flat_slope = fit([flat])
    assert .8 < falling_slope < 1.5 and flat_slope < .01


def test_merges_and_three_child_links_count_as_unclassified_observation_flows():
    from lfct_growth_model import history

    before, after = [1, 2, 3], [4, 5, 6, 7]
    field = {'hours':[0,1], 'counts':[3,4], 'spots':[[i,spot,0,0] for i,group in enumerate([before, after]) for spot in group],
             'edges':[[1,4],[2,4],[3,5],[3,6],[3,7]]}
    h = history(field)
    assert h['division'].tolist()==[0] and h['entries'].tolist()==[4] and h['exits'].tolist()==[3]
    assert h['present']==[(False,0.)]*4
