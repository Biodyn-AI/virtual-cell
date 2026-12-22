from hashlib import sha256
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import repeat_neighbor_evaluate as study
from scripts.repeat_surface_score import loss_table


class Constant(torch.nn.Module):
    def __init__(self, local):
        super().__init__()
        self.register_buffer('probability', torch.zeros(()))
        self.local = local

    def forward(self, ref, query):
        assert not self.training and not torch.is_grad_enabled()
        assert ref.shape == (1, 16, 13) and query.shape == (1, 768, 7)
        assert self.local == (self.probability.item() > .4)
        return self.probability.expand(1, 768, 6, 64)


def test_checkpoint_order_visible_rows_and_replay(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, 'scripts.repeat_neighbor_learning', SimpleNamespace(network=Constant))
    for mode, value in [('stable', .1), ('spectrum', .3)]:
        path = tmp_path / (mode + '_neighbor.pt')
        torch.save({'global': {'probability': torch.tensor(value)},
                    'local': {'probability': torch.tensor(value + .4)}}, path)
        path.with_suffix('.sha256').write_text(sha256(path.read_bytes()).hexdigest() + '  ' + path.name)
    models, hashes = study.load(tmp_path)
    assert hashes[path.name] == sha256(path.read_bytes()).hexdigest()
    packet = {key: np.ones(shape, dtype=np.int32) for key, shape in
              [('x', (16, 7)), ('y', (16, 6)), ('query', (768, 7))]}
    field = study.predict(models, packet)
    assert list(field) == ['stable_global', 'spectrum_global', 'stable_local', 'spectrum_local',
                           'global', 'half', 'local']
    for estimate, expected in zip(field.values(), [.1, .3, .5, .7, .2, .4, .6], strict=True):
        np.testing.assert_allclose(estimate, expected)
    with pytest.raises(ValueError):
        study.predict(models, {**packet, 'query': packet['query'][:-1]})
    with pytest.raises(ValueError):
        study.predict(models, {**packet, 'target': np.ones((768, 6))})
    path.write_bytes(b'changed')
    with pytest.raises(ValueError):
        study.load(tmp_path)

    cdf = np.stack(list(field.values()))
    ids = np.arange(768)
    output = tmp_path / 'participant.npz'
    digest = study.save(output, cdf, ids)
    assert digest == study.save(output, cdf, ids) == sha256(output.read_bytes()).hexdigest()
    with np.load(output) as saved:
        assert set(saved.files) == {'cdf', 'ids'} and saved['cdf'].shape == (7, 768, 6, 64)
        np.testing.assert_array_equal(saved['cdf'], cdf)
        np.testing.assert_array_equal(saved['ids'], ids)
    with pytest.raises(ValueError):
        study.save(output, cdf, ids[::-1])


def test_new_scores_match_direct_mixture_integration():
    rng = np.random.default_rng(42)
    cdf = np.sort(rng.random((7, 17, 6, 64)), axis=-1)
    cdf[-1] = (cdf[2] + cdf[3]) / 2
    y = rng.integers(30, size=(17, 6))
    names, losses, marker = study.score(cdf, y)
    assert len(set(names)) == len(names) == len(losses) == 52 and names[-1] == 'local'
    assert marker.shape == (7, 6)
    assert losses[names.index('stable_local+spectrum_local')] == pytest.approx(losses[-1])
    for label, weight in [('25:', .25), ('', .5), ('75:', .75)]:
        mix = weight * cdf[0] + (1 - weight) * cdf[-2]
        actual = losses[[names.index(label + 'stable_global+half'), -1]]
        np.testing.assert_allclose(actual, loss_table(np.stack([mix, cdf[-1]]), y)[:2], atol=1e-12)


def comparison_inputs():
    donors = ['a', 'b', 'c']
    old = dict(methods=[str(i) for i in range(8401)], scores=np.full((3, 8401), 5.), donors=donors)
    split = dict(methods=[str(i) for i in range(288)],
                 sites={'Stanford': dict(scores=np.full((3, 288), 4.), donors=donors)})
    capture = dict(methods=[str(i) for i in range(51)] + ['stress'],
                   sites={'Stanford': dict(scores=np.full((3, 52), 3.), donors=donors)})
    capture['sites']['Stanford']['scores'][:, -1] = 2.
    names = study.score(np.zeros((7, 2, 6, 64)), np.zeros((2, 6)))[0]
    scores = np.full((3, 52), 8.)
    scores[:, [names.index('stable_local+spectrum_local'), -1]] = 1.
    scores[:, names.index('stable_local')] = 4.
    scores[:, names.index('25:stable_local+spectrum_local')] = 1.5
    return donors, old, split, capture, names, scores


def test_remove_only_identical_pair_and_include_all_prior_forecasts():
    comparisons = study.assess('Stanford', *comparison_inputs(), draws=64)
    assert comparisons['inclusive']['competitors'] == 8792
    assert comparisons['inclusive']['winner'] == 'stable_local+spectrum_local'
    assert comparisons['distinct']['competitors'] == 8791
    assert comparisons['distinct']['winner'] == '25:stable_local+spectrum_local'
    assert comparisons['previous']['competitors'] == 8741
    assert comparisons['previous']['winner'] == 'capture:stress'
    assert comparisons['previous']['percent'] == pytest.approx(50.)
    assert comparisons['stress']['percent'] == pytest.approx(50.)
    assert comparisons['stable_paired']['percent'] == pytest.approx(50.)
    assert comparisons['spectrum_paired']['percent'] == pytest.approx(0.)
    assert set(comparisons) == {*study.INDIVIDUALS[:-1], 'inclusive', 'distinct', 'previous', 'stress',
                                'stable_paired', 'spectrum_paired'}
    assert all(c['seed'] == 219 and c['draws'] == 64 for c in comparisons.values())


@pytest.mark.parametrize('which', ['short', 'split', 'capture'])
def test_reject_any_participant_reordering(which):
    donors, old, split, capture, names, scores = comparison_inputs()
    {'short': old, 'split': split['sites']['Stanford'],
     'capture': capture['sites']['Stanford']}[which]['donors'] = donors[::-1]
    with pytest.raises(ValueError):
        study.assess('Stanford', donors, old, split, capture, names, scores, draws=64)
