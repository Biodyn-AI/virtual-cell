import gzip
import hashlib
import json

import pytest

from scripts import repeat_external_summary as summary


def example(tmp_path):
    sites = ['CAVA', 'Immuno']
    donors = {s: [s + '-private-' + str(k) for k in range(3)] for s in sites}
    bounds = dict(interval97_5=[-1.25, 2.5])
    balanced = dict(rival='balanced', gain=-.001, gain_percent=-.25, gain_percent_uncertainty=bounds,
                    wins=1, losses=1, ties=1, donor_gains=[-.1, .2, 0.])
    cost = dict(supplementary=True, protocols=dict(full=219, short=220), verified={}, sites={})
    for site in sites:
        matched = dict(cost_percent=4., cost_percent_uncertainty=dict(interval97_5=[2., 6.]),
                       wins_16=1, wins_128=2, ties=0)
        cost['sites'][site] = dict(donors=donors[site], costs=dict(matched=matched),
                                   within={budget: dict(balanced=balanced) for budget in ('short', 'full')})
    files = []
    for protocol, label in [(219, 'full'), (220, 'short'), (221, 'pattern')]:
        pattern = label == 'pattern'
        report = dict(protocol=protocol, nominee='pattern' if pattern else 'matched', sites={})
        if pattern:
            report.update(parent={'release': 'joint'}, released='now')
        else:
            report.update(budget=label, reference_cells=128 if label == 'full' else 16,
                          issued={'release': 'joint'}, authorization={'utc': 'now'})
        for site in sites:
            def stats(winner, competitors=1):
                return dict(winner=winner, donors=3, rank=2, competitors=competitors, percent=-.4,
                            percent_uncertainty=bounds, serial_bootstrap_lower=-.00015,
                            donor_gains_vs_point_rival=[-.1, .2, -.3])
            rivals = 33675 if pattern else 19437
            row = dict(donors=donors[site], pools=['A', 'B', 'A'], primary=stats('25:a+b', rivals),
                       batch=dict(stats('weighted', rivals), donors=2, batches=['A', 'B'],
                                  donor_gains_vs_point_rival=[.1, -.2]),
                       assignment=dict(stats('random'), permutation_p=1/1001))
            if pattern:
                row.update({name: stats(name) for name in ('recombined', 'factorized', 'independent')})
                row['independent'].update(percent=None, percent_uncertainty=None)
            else:
                row['conventional'] = stats('kumo+cytovi', 780)
                row['primary']['every_fixed_rival'] = dict(balanced=dict(gain=-.001))
            report['sites'][site] = row
        path = tmp_path / (label + '.json.gz')
        path.write_bytes(gzip.compress(json.dumps(report).encode()))
        files.append(path)
        if not pattern:
            cost['verified'][label + '/scores.json.gz'] = hashlib.sha256(path.read_bytes()).hexdigest()
    extra = tmp_path / 'cost.json'
    extra.write_text(json.dumps(cost))
    return [*files[:2], extra, files[-1]]


def test_summary_uses_relative_intervals_ranks_and_paired_wins(tmp_path):
    text = summary.render(*example(tmp_path))
    assert text.count('| Site |') == 2 and '97.5%' in text
    for token in ('25:a+b', 'kumo+cytovi', 'balanced', 'recombined', 'factorized', 'independent',
                  '2/19,438', '2/33,676', '2/781', '2/2', '1/3', '1/2', 'p=0.000999',
                  '-0.00015', '-0.250 [-1.250, +2.500]', '+4.000% [+2.000, +6.000]', 'undefined'):
        assert token in text
    assert '-private-' not in text and 'superior' not in text.lower()


@pytest.mark.parametrize('bad', ['digest', 'participants', 'parent', 'interval', 'wins'])
def test_incompatible_inputs_fail_before_writing(tmp_path, bad):
    full, short, cost, pattern = example(tmp_path)
    if bad in ('digest', 'wins'):
        stored = json.loads(cost.read_bytes())
        if bad == 'digest':
            stored['verified']['short/scores.json.gz'] = 'bad'
        else:
            stored['sites']['CAVA']['costs']['matched']['wins_128'] = 1
        cost.write_text(json.dumps(stored))
    else:
        stored = json.loads(gzip.decompress(pattern.read_bytes()))
        if bad == 'participants':
            stored['sites']['Immuno']['donors'].reverse()
        elif bad == 'interval':
            stored['sites']['CAVA']['recombined']['percent_uncertainty']['interval97_5'] = [5., 1.]
        else:
            stored['parent'] = {}
        pattern.write_bytes(gzip.compress(json.dumps(stored).encode()))
    with pytest.raises(ValueError):
        summary.render(full, short, cost, pattern)


def test_stdout_and_exclusive_output(tmp_path, capsys):
    paths = list(map(str, example(tmp_path)))
    summary.main(paths)
    text = capsys.readouterr().out
    destination = tmp_path / 'results.md'
    summary.main([*paths, '--out', str(destination)])
    assert destination.read_text() == text
    with pytest.raises(FileExistsError):
        summary.main([*paths, '--out', str(destination)])
