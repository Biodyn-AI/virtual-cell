import numpy as np
from scripts import protein1128_score as score


def test_equal_programs_give_each_table_equal_mass_within_program():
    packets = {'UPMC1_0': 6., 'UPMC2_0': 0., 'UPMC2_1': 4.,
               'Columbia1_0': 1., 'LaJolla1_0': 2.}
    first = score.aggregate(packets, primary=True)
    full = score.aggregate(packets, primary=False)
    assert first['UPMC'] == 3. and full['UPMC'] == 4.
    assert first['equal_programs'] == 2.
    assert full['equal_programs'] == 7. / 3


def test_independent_replay_handles_ties_and_mixture_directions():
    rng = np.random.default_rng(128)
    proposals = {k: rng.uniform(size=(20, 6)) for k in ('a', 'b', 'c', 'candidate')}
    counts = rng.integers(0, 3, size=(20, 6))
    counts[:, 0] = 0
    _, losses = score.compare(proposals, counts, 3)
    replayed = score.direct(np.stack(list(proposals.values())), counts, 3)
    np.testing.assert_allclose(replayed, losses, atol=1e-14)


def test_matched_ablation_replaces_only_the_attention_arms():
    from scripts.protein1128_ablation import ablate
    toy = dict(local1116=.7, attention=.2, rehearsal=.4, base1128=.3, tuned1128=.5, fallback=.5)
    assert np.isclose(ablate(toy), .55)
