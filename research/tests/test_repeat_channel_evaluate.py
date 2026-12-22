from hashlib import sha256
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import repeat_channel_evaluate as study
from scripts.repeat_surface_score import GRID, WIDTHS


class Constant(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('probability', torch.zeros(()))

    def forward(self, ref, query):
        assert not self.training and not torch.is_grad_enabled()
        assert ref.shape == (1, 128, 13) and query.shape == (1, 768, 7)
        return self.probability.expand(1, 768, 6, 64)


def test_frozen_inputs_and_weighted_forecast(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, 'scripts.repeat_channel_learning', SimpleNamespace(network=Constant))
    for mode, value in [('stable', .1), ('spectrum', .3)]:
        path = tmp_path / (mode + '_channel.pt')
        torch.save({'base': {'probability': torch.tensor(value)},
                    'shift': {'probability': torch.tensor(value + .4)}}, path)
        path.with_suffix('.sha256').write_text(sha256(path.read_bytes()).hexdigest() + '  ' + path.name)
    models, hashes = study.load(tmp_path)
    assert hashes[path.name] == sha256(path.read_bytes()).hexdigest()
    packet = {key: np.ones(shape, dtype=np.int32) for key, shape in
              [('x', (128, 7)), ('y', (128, 6)), ('query', (768, 7))]}
    experts = {k: np.full((768, 6, 64), value, dtype='f') for k, value in
               zip(study.EXPERTS, (.1, .2, .9, .4, .5), strict=True)}
    field = study.predict(models, packet, dict(reversed(experts.items())))
    assert list(field) == [*study.EXPERTS, 'stable_base', 'spectrum_base', 'stable_shift',
                           'spectrum_shift', 'base', 'shift', 'combined', 'channel']
    expected = [.1, .2, .9, .4, .5, .1, .3, .5, .7, .2, .6, .4, .54]
    for cdf, value in zip(field.values(), expected, strict=True):
        np.testing.assert_allclose(cdf, value, rtol=1e-6)
    with pytest.raises(ValueError):
        study.predict(models, {**packet, 'target': np.ones((768, 6))}, experts)
    with pytest.raises(ValueError):
        study.predict(models, {**packet, 'x': packet['x'][:16]}, experts)
    path.write_bytes(b'changed')
    with pytest.raises(ValueError):
        study.load(tmp_path)


def test_all_211_marker_scores_match_direct_mixtures():
    rng = np.random.default_rng(42)
    cdf = np.sort(rng.random((13, 11, 6, 64)), axis=-1).astype('f')
    y = rng.integers(30, size=(11, 6))
    names, losses, marker = study.score(cdf, y)
    assert len(set(names)) == len(names) == len(losses) == 211 and names[-1] == 'channel'
    assert marker.shape == (211, 6)
    for j, name in enumerate(names):
        left, _, right = name.split(':')[-1].partition('+')
        prediction = cdf[study.INDIVIDUALS.index(left)].astype(float)
        if right:
            assert 'channel' not in (left, right)
            weight = float(name.split(':')[0]) / 100 if ':' in name else .5
            other = cdf[study.INDIVIDUALS.index(right)].astype(float)
            prediction = weight * prediction + (1 - weight) * other
        expected = (((prediction - (y[..., None] <= GRID[:-1]))**2) @ WIDTHS).mean(0)
        np.testing.assert_allclose(marker[j], expected, atol=1e-12, rtol=0.)
        assert losses[j] == pytest.approx(expected.mean(), abs=1e-12)


@pytest.mark.parametrize(('site', 'count'), [('Stanford', 5554), ('Miami', 7322)])
def test_complete_field_and_paired_comparisons(site, count):
    donors = ['a', 'b', 'c']
    old = dict(donors=donors, methods=[*study.EXPERTS, *map(str, range(count - 5))],
               scores=np.full((3, count), 8.))
    risk = dict(methods=[*study.EXPERTS, *map(str, range(140)), 'risk'],
                sites={site: dict(donors=donors, scores=np.full((3, 146), 8.))})
    risk['sites'][site]['scores'][:, -1] = 2.
    names = study.score(np.zeros((13, 2, 6, 64)), np.zeros((2, 6)))[0]
    scores = np.full((3, 211), 8.)
    for key, value in [('channel', 1.), ('stable_shift', 4.), ('shift', 6.), ('kumo+base', 1.5)]:
        scores[:, names.index(key)] = value
    contrasts = study.assess(site, donors, old, risk, names, scores, draws=40)
    assert set(contrasts) == {*study.INDIVIDUALS[:-1], 'field', 'previous', 'paired',
                              'stable_paired', 'spectrum_paired'}
    assert contrasts['field']['competitors'] == count + 146 + 210
    assert contrasts['field']['winner'] == 'kumo+base'
    assert contrasts['previous']['competitors'] == count + 146
    assert contrasts['previous']['winner'] == 'risk:risk'
    assert contrasts['previous']['percent'] == pytest.approx(50.)
    assert contrasts['paired']['percent'] == pytest.approx(25.)
    assert contrasts['stable_paired']['percent'] == pytest.approx(50.)
    assert contrasts['spectrum_paired']['percent'] == pytest.approx(0.)
    assert all(c['seed'] == 219 and c['draws'] == 40 for c in contrasts.values())
    risk['sites'][site]['donors'] = donors[::-1]
    with pytest.raises(ValueError):
        study.assess(site, donors, old, risk, names, scores, draws=40)
