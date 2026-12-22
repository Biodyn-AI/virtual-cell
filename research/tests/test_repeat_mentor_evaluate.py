import json

import numpy as np
import pytest

from scripts import repeat_mentor_evaluate as study


def forecasts(count, cells=4):
    rng = np.random.default_rng(count)
    return np.sort(rng.random((count, cells, 6, 64), dtype=np.float32), axis=-1)


def test_nomination_order_and_mentor_use_only_the_six_controls_and_reliability():
    cdf = forecasts(21)
    fields = dict(zip(study.INDIVIDUALS, cdf, strict=True))
    made = study.combine({k: fields[k] for k in study.CONTROLS[::-1]}, cdf[6],
                         {k: fields['capture_' + k] for k in study.capture.INDIVIDUALS},
                         {k: fields['neighbor_' + k] for k in study.neighbor.INDIVIDUALS})
    assert made.dtype == np.float32
    cdf[6] = .4 * cdf[5] + .35 * cdf[4] + .25 * cdf[6]
    np.testing.assert_array_equal(made, cdf)
    with pytest.raises(ValueError):
        study.combine({}, cdf[6], {}, {})


def test_marker_scores_match_direct_float64_mixtures_without_candidate_pairs():
    old = ['a', 'b', 'reliability']
    bank, cdf = forecasts(3), forecasts(21)
    spec = dict(names=['b', 'a'], deploy=dict(mean=[.3, .7], minimax=[.6, .4]))
    mix = study.mixtures(spec, old, bank)
    expected = .3 * bank[1].astype(float) + .7 * bank[0].astype(float)
    np.testing.assert_allclose(mix[0], expected, rtol=0, atol=1e-15)
    y = np.arange(24).reshape(4, 6)
    names, marker, historical, mixture_losses = study.score(cdf, old, bank, mix, y)
    assert names[:6] == ['stable_hard', 'spectrum_hard', 'stable_soft', 'spectrum_soft', 'hard', 'soft']
    assert names[6] == 'stable_hard+spectrum_hard' and names[-2] == '75:soft+minimax'
    assert names[-1] == 'mentor' and not any('mentor' in k for k in names[:-1])

    def direct(predicted):
        return ((predicted - (y[..., None] <= study.GRID[:-1])) ** 2).mean(0) @ study.WIDTHS

    controls = dict(zip(study.INDIVIDUALS + old + ['mean', 'minimax'],
                        np.concatenate([cdf, bank, mix]), strict=True))
    for label, actual in zip(names, marker, strict=True):
        prefix, _, pair = label.rpartition(':')
        w = int(prefix) / 100 if prefix else .5
        i, _, j = pair.partition('+')
        expected = direct(w * controls[i] + (1 - w) * controls[j] if j else controls[i])
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-14)
    np.testing.assert_allclose(historical, np.stack([direct(controls[k]) for k in old]).T)
    np.testing.assert_allclose(mixture_losses, [direct(k).mean() for k in mix])
    cdf[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        study.score(cdf, old, bank, mix, y)


def fixture(protocol):
    names = study.original.METHODS[protocol]
    prior = dict(donors=['A', 'B', 'C'], methods=names, scores=np.full((3, len(names)), 4.))
    prior['scores'][:, names.index('kumo+cytovi')] = 3.5
    prior['scores'][:, names.index('reliability')] = 3.8
    new = study.methods(study.singles(protocol))
    row = dict(donors=prior['donors'], methods=new, scores=np.full((3, len(new)), 4.),
               capture=np.full((3, 52), 4.), neighbor=np.full((3, 52), 4.),
               mixtures=np.full((3, 2), 3.9))
    row['scores'][:, new.index('soft')] = 3.
    row['scores'][:, new.index('25:soft+reliability')] = [2., 2., 3.]
    row['scores'][:, -1] = 2.5
    history = {}
    for name, labels in [('split', list(map(str, range(288)))),
                         ('capture', study.capture.INDIVIDUALS + list(map(str, range(45)))),
                         ('neighbor', study.neighbor.INDIVIDUALS + list(map(str, range(45)))),
                         ('mixtures', ['mean', 'minimax'])]:
        scores = np.full((3, 288), 4.) if name == 'split' else row[name]
        sub = dict(donors=prior['donors'].copy(), scores=scores.copy(), mixtures=row['mixtures'].copy())
        history[name] = dict(methods=labels, sites={'Berlin': sub})
    history['split']['sites']['Berlin']['scores'][:, -1] = 3.25
    return prior, row, history


@pytest.mark.parametrize('protocol,site,original,expanded,individuals', [
    (215, 'Berlin', 8795, 10502, 98),
    (218, 'Miami', 9429, 11208, 102),
])
def test_full_fields_keep_budgets_and_paired_comparisons(protocol, site, original, expanded, individuals):
    prior, row, history = fixture(protocol)
    stats = study.assess(site, protocol, prior, row, history, draws=64)
    assert len(stats) == 14
    assert stats['field']['competitors'] == expanded
    assert stats['field']['winner'] == '25:soft+reliability'
    assert stats['field']['rank'] == 2 and stats['field']['seed'] == 219
    assert stats['previous']['competitors'] == original
    assert stats['previous']['winner'] == ('split:287' if protocol == 215 else 'prior:kumo+cytovi')
    assert stats['conventional']['competitors'] == 780
    assert stats['single']['competitors'] == individuals
    assert stats['single']['winner'] == 'soft'
    assert stats['paired']['winner'] == 'hard' and stats['paired']['loss'] == 3.
    assert stats['stable_paired']['winner'] == 'stable_hard'
    assert stats['spectrum_paired']['winner'] == 'spectrum_hard'
    assert stats['reliability']['loss'] == 2.5


@pytest.mark.parametrize('bad', ['donor', 'scores', 'methods', 'mixtures'])
def test_mismatched_history_rejected(bad):
    prior, row, history = fixture(215)
    if bad == 'donor':
        history['split']['sites']['Berlin']['donors'].reverse()
    elif bad == 'scores':
        row['capture'][0, 0] += .001
    elif bad == 'methods':
        row['methods'].reverse()
    else:
        row['mixtures'][1, 0] += .001
    with pytest.raises(ValueError):
        study.assess('Berlin', 215, prior, row, history, draws=16)


def test_packet_banks_bound_to_issued_manifest_and_original_donors(tmp_path):
    root = tmp_path / 'issued'
    root.mkdir()
    donors = ['Berlin-a', 'Berlin-b']
    names = study.singles(215)
    bank = dict(methods=names, nominee='reliability', entries=dict.fromkeys(donors))
    path = root / 'Berlin_bank.json'
    path.write_text(json.dumps(bank))
    sha = study.digest(path)
    (root / 'authorized.json').write_text(json.dumps(dict(banks={'Berlin': sha})))
    audit = dict(score_sha256='abc', bank_sha256=sha)
    replay = dict(protocol=215, nominee='reliability', score_sha256='abc', sites={'Berlin': audit})
    (root / 'replay.json').write_text(json.dumps(replay))
    receipts = {}
    for label, inputs in [('issued', [path]), ('scored', [root / 'authorized.json', root / 'replay.json'])]:
        manifest = root / (label + '.sha256')
        manifest.write_text(''.join(f'{study.digest(p)}  {p.name}\n' for p in inputs))
        receipts[label] = dict(stage=label, release=study.digest(manifest))
        (root / (label + '.json')).write_text(json.dumps(receipts[label]))
    rows = dict(Berlin=dict(donors=donors))
    banks, issued, scored = study.verify(root, 215, rows, receipts, 'abc')
    assert banks['Berlin'] == bank and issued[path.name] == sha and 'replay.json' in scored
    with pytest.raises(ValueError):
        study.verify(root, 215, rows, receipts, 'changed')
    with pytest.raises(ValueError):
        study.verify(root, 215, dict(Berlin=dict(donors=donors[::-1])), receipts, 'abc')
    path.write_text('different bytes')
    with pytest.raises(ValueError):
        study.verify(root, 215, rows, receipts, 'abc')


def test_reduced_site_applies_earlier_weights_and_rechecks_prior_marker_scores(monkeypatch):
    old = study.singles(218)
    sample = {'ids': np.arange(4)}
    y = np.arange(24).reshape(4, 6)
    bank = forecasts(len(old))
    spec = dict(names=old[:2], deploy=dict(mean=[.5, .5], minimax=[.6, .4]))
    models, history = {}, {}
    for label, module in dict(mentor=study.mentor, **study.OTHER).items():
        preds = forecasts(len(module.INDIVIDUALS))
        models[label] = dict(zip(module.INDIVIDUALS, preds, strict=True))
        monkeypatch.setattr(module, 'predict', lambda model, packet: model)
        if label != 'mentor':
            history[label] = dict(methods=module.score(preds, y)[0])
    expected = ((bank.astype(float) - (y[..., None] <= study.GRID[:-1])) ** 2).mean(1) @ study.WIDTHS
    cdf, scores = study.participant(models, sample, old, bank, y, spec, history, expected.T)
    assert scores['marker_losses'].shape == (1780, 6) and scores['capture'].shape == (52,)
    assert scores['neighbor'].shape == (52,) and scores['mixtures'].shape == (2,)
    np.testing.assert_array_equal(cdf[6], .4 * cdf[5] + .35 * cdf[4] + .25 * bank[old.index('reliability')])
    expected[-1, -1] += .01
    with pytest.raises(ValueError):
        study.participant(models, sample, old, bank, y, spec, history, expected.T)
