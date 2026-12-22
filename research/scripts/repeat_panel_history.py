"""Read only the two replayed 128-reference seven-marker studies, one donor at a time."""
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.repeat_adaptive_panel import EXPERTS, moments
from scripts.repeat_panel_holdout import digest
from scripts.repeat_short_packets import signed, stage
from scripts.repeat_sparse_issue import read
from scripts.repeat_sparse_score import GRID, TARGETS, read_panel, settings

# Pin the recovery records themselves, including the signed stage and score digests.
RECOVERY = {
    'sparse': 'd209c57a0955d6da4cfcb37367865c5c5057540cc3b3ef0dc5931df5a19840c0',
    'pooled': '0bd20dd2a1bb597a9c170af61cdf80f44af8988f9713f4d123006f0dd49d5bcf',
}


def _load(prefix):
    if prefix not in RECOVERY:
        raise ValueError('Expected a released sparse or pooled study')
    protocol = {'sparse': 213, 'pooled': 214}[prefix]
    receipt = Path(f'results/repeat_{prefix}_recovery.json')
    if digest(receipt) != RECOVERY[prefix]:
        raise ValueError('Changed recovery record')
    recovery = json.loads(receipt.read_bytes())
    path = Path(f'results/repeat_{prefix}_scores.json.gz')
    sha = recovery['outputs_sha256'][str(path)]
    if digest(path) != sha:
        raise ValueError('Changed historical scores')
    with gzip.open(path) as stream:
        report = json.load(stream)
    sites = settings(protocol)[0]
    if (report['protocol'] != protocol or report['nominee'] != prefix
            or report['markers'] != list(TARGETS) or report['grid'] != GRID.tolist()
            or report['primary_sites'] != list(sites) or set(report['sites']) != set(sites)
            or report['issued'] != recovery['stages']['issued']
            or report['authorization']['utc'] != recovery['authorized_utc']):
        raise ValueError('Different historical panel or release')
    return report, recovery['stages'], sha


def scores(prefix):
    """Return all original competitors and participant scores in the validated archive."""
    return _load(prefix)[0]


def history(sparse: Path, pooled: Path):
    for prefix, root in (('sparse', sparse), ('pooled', pooled)):
        report, receipts, sha = _load(prefix)
        for name in ('issued', 'scored'):
            if json.loads((root / (name + '.json')).read_bytes()) != receipts[name]:
                raise ValueError('Different historical receipt')
        issued, scored = stage(root, 'issued'), stage(root, 'scored')
        auth = json.loads(signed(root, 'authorized.json', scored).read_bytes())
        replay = json.loads(signed(root, 'replay.json', scored).read_bytes())
        if (auth != report['authorization'] or replay['score_sha256'] != sha
                or replay['protocol'] != report['protocol'] or replay['nominee'] != prefix
                or replay['sites'].keys() != report['sites'].keys()):
            raise ValueError('Different authorization or replay')

        for site in report['primary_sites']:
            row = report['sites'][site]
            key = site + '_bank.json'
            bank = json.loads(signed(root, key, issued).read_bytes())
            audit = replay['sites'][site]
            if (issued[key] != auth['banks'][site] or issued[key] != audit['bank_sha256']
                    or audit['score_sha256'] != sha or bank['nominee'] != prefix
                    or set(bank['entries']) != set(row['donors'])
                    or any(names.count(k) != 1 for names in (row['methods'], bank['methods']) for k in EXPERTS)):
                raise ValueError('Different forecast bank or participant roster')
            indices = [bank['methods'].index(k) for k in EXPERTS]
            columns = [row['methods'].index(k) for k in EXPERTS]
            for i, token in enumerate(row['donors']):
                filename = token + '.npz'
                path = signed(root, 'calibration/' + filename, issued)
                signed(root, 'final/' + filename, issued)
                signed(root, 'outcomes/' + filename, scored)
                sample = read(path)
                forecasts, y = read_panel(root, path, bank, protocol=report['protocol'])
                chosen = forecasts[indices]
                del forecasts
                # Check all six marker losses before exposing this donor to fitting.
                actual = moments(chosen, y).mean(0).diagonal(axis1=-2, axis2=-1)
                expected = np.asarray(row['marker_scores'][i])[:, columns]
                if not np.allclose(actual, expected, atol=2e-12, rtol=0.):
                    raise ValueError('Historical expert marker scores disagree')
                yield site, token, sample, dict(zip(EXPERTS, chosen, strict=True)), y
