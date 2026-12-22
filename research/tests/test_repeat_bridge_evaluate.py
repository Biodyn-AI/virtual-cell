"""Small synthetic cross-person transfer panels."""
from hashlib import sha256
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import repeat_bridge_evaluate as study
from scripts.repeat_surface_score import loss_table


def packet():
    rng = np.random.default_rng(42)
    return dict(x=rng.poisson(1, (128, 7)), y=rng.poisson(2, (128, 6)),
                query=rng.poisson(1, (768, 7)), reference_ids=np.arange(128), ids=np.arange(128, 896))


def test_networks_get_correct_reference_size_and_no_outcomes(tmp_path, monkeypatch):
    class Constant(torch.nn.Module):
        def __init__(self, n):
            super().__init__()
            self.register_buffer('probability', torch.zeros(()))
            self.n = n

        def forward(self, ref, query):
            assert not self.training and not torch.is_grad_enabled()
            assert ref.shape == (1, self.n, 13) and query.shape == (1, 768, 7)
            return self.probability.expand(1, 768, 6, 64)

    bridge = SimpleNamespace(network=lambda informed: Constant(128))
    monkeypatch.setitem(sys.modules, 'scripts.repeat_bridge_learning', bridge)
    monkeypatch.setattr(study, 'new_model', lambda: Constant(128))
    monkeypatch.setattr(study, 'adapted', lambda net: net)
    monkeypatch.setattr(study, 'sparse', lambda net, ref, q: net(ref, q))
    monkeypatch.setattr(study, 'anchored', lambda: Constant(16))
    for mode, value in [('stable', .1), ('spectrum', .3)]:
        for label, entries in [('bridge', {'blind': value, 'informed': value + .2}),
                               ('pooled', {'pooled': value + .4}), ('limited', {'anchored': value + .6})]:
            path = tmp_path / (mode + '_' + label + '.pt')
            torch.save({k: {'probability': torch.tensor(v)} for k, v in entries.items()}, path)
            path.with_suffix('.sha256').write_text(sha256(path.read_bytes()).hexdigest() + '  ' + path.name)
    models, hashes = study.load(tmp_path, tmp_path)
    assert len(hashes) == 6 and hashes[path.name] == sha256(path.read_bytes()).hexdigest()
    sample = packet()
    field = study.predict(models, sample)
    assert list(field) == study.INDIVIDUALS and len(field) == 39
    for k, value in [('blind', .2), ('informed', .4), ('contextual', .6), ('anchored', .8)]:
        np.testing.assert_allclose(field[k], value, atol=1e-6)
    with pytest.raises(ValueError):
        study.predict(models, {**sample, 'target': np.ones((768, 6))})
    path.write_bytes(b'changed')
    with pytest.raises(ValueError):
        study.load(tmp_path, tmp_path)


def test_indicator_is_personal_for_first_16_rows_and_all_queries(monkeypatch):
    def inspect(forest, train, query, labels):
        np.testing.assert_array_equal(train[:, -1], np.arange(128) < 16)
        np.testing.assert_array_equal(query[:, -1], 1)
        assert train.shape == (128, 8) and query.shape == (768, 8)
        return np.tile(labels.mean(0), (len(query), 1))
    monkeypatch.setattr(study, 'leaf_cdf', inspect)
    assert study.indicator_forest(packet()).shape == (768, 6, 64)


def synthetic_scores():
    rng = np.random.default_rng(42)
    cdf = np.sort(rng.random((39, 5, 6, 64)), axis=-1)
    first, second = [study.INDIVIDUALS.index(k) for k in study.DUPLICATE.split('+')]
    cdf[-1] = (cdf[first] + cdf[second]) / 2
    y = rng.integers(30, size=(5, 6))
    return cdf, y, *study.score(cdf, y)


def test_generated_pairs_match_direct_scores_per_marker():
    cdf, y, labels, loss, marker = synthetic_scores()
    assert len(labels) == len(set(labels)) == 2148 and labels[-1] == 'informed'
    assert marker.shape == (2148, 6)
    np.testing.assert_allclose(marker[labels.index(study.DUPLICATE)], marker[-1], atol=1e-12)
    for prefix, w in [('25:', .25), ('', .5), ('75:', .75)]:
        index = labels.index(prefix + '+'.join(study.INDIVIDUALS[:2]))
        mix = w * cdf[0] + (1 - w) * cdf[1]
        np.testing.assert_allclose(loss[index], loss_table(mix[None], y)[0], atol=1e-12)
        for j in range(6):
            expected = loss_table(mix[None, :, j:j+1], y[:, j:j+1])[0]
            np.testing.assert_allclose(marker[index, j], expected, atol=1e-12)


def test_helper_exclusion_and_algebraic_duplicate_sensitivity():
    *_, names, _, _ = synthetic_scores()
    scores = np.full((3, len(names)), 4.)
    scores[:, -1] = scores[:, names.index(study.DUPLICATE)] = 1.
    previous = np.full((5, 8401), 5.)
    previous[:, 0] = 2.
    previous[[1, 3], 0] = 0.
    old = dict(methods=['anchored'] + [str(i) for i in range(8400)], donors=list('abcde'),
               scores=previous)
    scores[:, names.index('anchored')] = 2.
    summary = study.assess(old, list('ace'), list('bd'), names, scores, draws=64)
    assert summary['inclusive']['competitors'] == 10548
    assert summary['inclusive']['winner'] == study.DUPLICATE
    assert summary['inclusive']['percent'] == pytest.approx(0.)
    assert summary['distinct']['competitors'] == 10547
    assert summary['distinct']['percent'] == pytest.approx(50.)
    assert summary['previous']['competitors'] == 8401
    assert summary['previous']['percent'] == pytest.approx(50.)
    assert summary['pooled_distinct']['competitors'] == 2034
    assert summary['pooled_distinct']['percent'] == pytest.approx(75.)
    assert set(summary) == {'inclusive', 'distinct', 'pooled_distinct', 'previous', 'blind',
                            'contextual', 'anchored', 'indicator_forest', 'stable_paired', 'spectrum_paired'}
    with pytest.raises(ValueError):
        study.assess(old, list('ace'), list('be'), names, scores, draws=64)
    with pytest.raises(ValueError):
        study.assess(old, list('eca'), list('bd'), names, scores, draws=64)


def test_no_helper_in_query_iterator():
    earlier = dict(sites={'Stanford': dict(donors=list('abcde'), scores=[[1]]*5)})
    selected = {'Stanford': dict(donors=list('ace'), helpers=list('bd'))}
    filtered = study.recipient_report(earlier, selected)
    assert filtered['sites'] == {'Stanford': {'donors': list('ace')}}
    assert earlier['sites']['Stanford']['donors'] == list('abcde')
    selected['Stanford']['donors'] = list('abc')
    with pytest.raises(ValueError):
        study.recipient_report(earlier, selected)


def test_all_forecasts_saved_before_any_score_read(tmp_path, monkeypatch):
    sites = {'Stanford': 17, 'Berlin': 15}
    donors = {s: [f'{s}-{j:02}' for j in range(n + 2)] for s, n in sites.items()}
    folder = tmp_path / 'calibration'
    folder.mkdir()
    (tmp_path / 'inputs.sha256').write_bytes(b'inputs')
    (tmp_path / 'design.sha256').write_bytes(b'design')
    cdf, y, names, losses, _ = synthetic_scores()
    sample = dict(ids=np.arange(len(y)))

    def packets(*args):
        for site, keys in donors.items():
            for key in keys[2:]:
                (folder / (key + '.npz')).write_text(key)
                yield site, key, keys[:2], sample

    def history(*args):
        assert len(list((tmp_path / 'forecasts').glob('*.npz'))) == 32
        previous = {s: dict(donors=keys) for s, keys in donors.items()}
        return dict(protocol=215, reference_cells=16, sites=previous, markers=list('abcdef'),
                    grid=study.GRID.tolist()), 'prior'

    def outcomes(root, report, source):
        assert source == 'prior'
        for site, keys in donors.items():
            assert report['sites'][site] == dict(donors=keys[2:])
            for key in keys[2:]:
                yield site, key, sample, y

    monkeypatch.setattr(study, 'stage', lambda *args: {})
    monkeypatch.setattr(study, 'signed', lambda *args: None)
    monkeypatch.setattr(study, 'load', lambda *args: ({}, {}))
    monkeypatch.setattr(study.inputs, 'released', packets)
    monkeypatch.setattr(study, 'predict', lambda *args: dict(zip(study.INDIVIDUALS, cdf)))
    monkeypatch.setattr(study, 'report_file', history)
    monkeypatch.setattr(study, 'released', outcomes)
    monkeypatch.setattr(study, 'assess', lambda *args: {})
    report = study.run(tmp_path, tmp_path, tmp_path)
    assert report['methods'] == names and len(report['forecasts']) == 32
    for site, row in report['sites'].items():
        assert np.shape(row['marker_losses']) == (sites[site], len(names), 6)
        np.testing.assert_array_equal(row['scores'][0], losses)
    path = tmp_path / 'forecasts' / (donors['Berlin'][2] + '.npz')
    np.savez(path, changed=True)
    with pytest.raises(ValueError, match='Unexpected saved forecast'):
        study.run(tmp_path, tmp_path, tmp_path)
