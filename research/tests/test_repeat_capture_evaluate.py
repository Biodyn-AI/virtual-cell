from hashlib import sha256
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import repeat_capture_evaluate as study
from scripts.repeat_surface_score import loss_table


class Constant(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('probability', torch.zeros(()))

    def forward(self, ref, query):
        assert not self.training and not torch.is_grad_enabled()
        assert ref.shape == (1, 16, 13) and query.shape == (1, 768, 7)
        return self.probability.expand(1, 768, 6, 64)


def test_load_and_predict_in_declared_order(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, 'scripts.repeat_capture_learning', SimpleNamespace(network=Constant))
    for mode, value in [('stable', .1), ('spectrum', .3)]:
        path = tmp_path / (mode + '_capture.pt')
        torch.save({'mild': {'probability': torch.tensor(value)},
                    'stress': {'probability': torch.tensor(value + .4)}}, path)
        path.with_suffix('.sha256').write_text(sha256(path.read_bytes()).hexdigest() + '  ' + path.name)
    models, hashes = study.load(tmp_path)
    assert hashes[path.name] == sha256(path.read_bytes()).hexdigest()
    packet = {key: np.ones(shape, dtype=np.int32) for key, shape in
              [('x', (16, 7)), ('y', (16, 6)), ('query', (768, 7))]}
    field = study.predict(models, packet)
    assert list(field) == ['stable_mild', 'spectrum_mild', 'stable_stress', 'spectrum_stress',
                           'mild', 'half', 'stress']
    for estimate, expected in zip(field.values(), [.1, .3, .5, .7, .2, .4, .6], strict=True):
        np.testing.assert_allclose(estimate, expected)
    with pytest.raises(ValueError):
        study.predict(models, {**packet, 'query': packet['query'][:-1]})
    with pytest.raises(ValueError):
        study.predict(models, {**packet, 'target': np.ones((768, 6))})
    path.write_bytes(b'changed')
    with pytest.raises(ValueError):
        study.load(tmp_path)


def test_new_scores_match_direct_mixture_integration():
    rng = np.random.default_rng(42)
    cdf = np.sort(rng.random((7, 17, 6, 64)), axis=-1)
    y = rng.integers(30, size=(17, 6))
    names, losses, marker = study.score(cdf, y)
    assert len(set(names)) == len(names) == len(losses) == 52 and names[-1] == 'stress'
    assert marker.shape == (7, 6)
    for label, w in [('25:', .25), ('', .5), ('75:', .75)]:
        mix = w * cdf[0] + (1 - w) * cdf[-2]
        actual = losses[[names.index(label + 'stable_mild+half'), -1]]
        np.testing.assert_allclose(actual, loss_table(np.stack([mix, cdf[-1]]), y)[:2], atol=1e-12)


def comparison_inputs():
    donors = ['a', 'b', 'c']
    old = dict(methods=[str(i) for i in range(8401)], scores=np.full((3, 8401), 5.), donors=donors)
    split = dict(methods=['stable_joint+spectrum_joint', 'better'] + [str(i) for i in range(286)],
                 sites={'Stanford': dict(scores=np.full((3, 288), 4.), donors=donors)})
    split['sites']['Stanford']['scores'][:, 1] = 2.
    joint = dict(methods=['joint'], sites={'Stanford': dict(marker_losses=np.full((3, 1, 6), 4.),
                                                             reference_draws=1, donors=donors)})
    names = study.score(np.zeros((7, 2, 6, 64)), np.zeros((2, 6)))[0]
    scores = np.full((3, 52), 8.)
    scores[:, -1] = 1.
    scores[:, names.index('stable_stress')] = 4.
    return donors, old, joint, split, names, scores


def test_reselection_and_direct_contrasts_include_both_modes():
    entries = comparison_inputs()
    comparisons = study.assess('Stanford', *entries, draws=64)
    assert comparisons['field']['winner'] == 'split:better'
    assert comparisons['field']['competitors'] == 8740
    assert comparisons['field']['percent'] == pytest.approx(50.)
    assert comparisons['previous']['competitors'] == 8401
    assert comparisons['previous']['percent'] == pytest.approx(80.)
    assert comparisons['joint']['percent'] == pytest.approx(75.)
    assert comparisons['stable_paired']['percent'] == pytest.approx(50.)
    assert comparisons['spectrum_paired']['percent'] == pytest.approx(0.)
    assert set(comparisons) == {*study.INDIVIDUALS[:-1], 'previous', 'field', 'joint',
                                'stable_paired', 'spectrum_paired'}


@pytest.mark.parametrize('which', ['short', 'joint', 'split'])
def test_reject_any_participant_reordering(which):
    donors, old, joint, split, names, scores = comparison_inputs()
    {'short': old, 'joint': joint['sites']['Stanford'],
     'split': split['sites']['Stanford']}[which]['donors'] = donors[::-1]
    with pytest.raises(ValueError):
        study.assess('Stanford', donors, old, joint, split, names, scores, draws=64)
