"""Bind the 221 nominal and transformed forecasts to the released parent study."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts import repeat_pattern_issue as issue
from scripts import repeat_pattern_replay as audit
from scripts import repeat_pattern_score as score
from scripts.repeat_external_packets import record
from scripts.repeat_external_panel import SITES
from scripts.repeat_panel_holdout import digest
from scripts.repeat_short_packets import signed, stage
from scripts.repeat_sparse_score import load_forecast, participants


def outcome(path, sample):
    with np.load(path) as src:
        y = src['y']
        if (set(src.files) != {'y', 'ids'} or not np.array_equal(sample['ids'], src['ids'])
                or y.shape != (768, 6) or y.dtype.kind not in 'ui' or y.min() < 0):
            raise ValueError('Different parent outcome or query identities')
    return issue.target.codes(y, issue.target.thresholds(sample['y']))


def decision(sites):
    if set(sites) != set(SITES):
        raise ValueError('Require both laboratories')
    return dict(replication_eligible=all(s['replication_eligible'] for s in sites.values()),
                serial_passes=all(s['serial_passes'] for s in sites.values()),
                association_supported=all(s['recombined']['interval97_5'][0] > 0 for s in sites.values()))


def evaluate(root, parent, *, saved=None, prepare=False):
    """The preparation pass reconstructs probability hashes without reading any query target."""
    registration = json.loads(signed(root, 'parent.json', stage(root, 'design')).read_bytes())
    original = stage(parent, 'issued')
    initial = stage(root, 'issued')
    for key in ('design', 'inputs'):
        if registration['stages'][key] != json.loads((parent / (key + '.json')).read_bytes()):
            raise ValueError('Changed parent study or participant list')
    inputs = stage(parent, 'inputs')
    names = issue.methods(registration['methods']['full'])
    if len(set(names)) != len(names) or len(names) != 151:
        raise ValueError('Unexpected joint pattern field')
    authorized = json.loads((parent / 'authorized.json').read_bytes())
    receipt = json.loads((root / 'issued.json').read_bytes())
    parent_release = json.loads((parent / 'issued.json').read_bytes())
    if (authorized['verified'][-1] != parent_release or receipt['verified_utc'] >= authorized['utc']
            or not json.loads(signed(root, 'timing.json', initial).read_bytes())['unreleased']):
        raise ValueError('Require verifiable forecast issuance before the parent release')
    header = dict(protocol=221, nominee='pattern', individuals=names, issued=receipt,
                  parent=parent_release, released=authorized['utc'])
    if not prepare:
        frozen = json.loads(signed(root, 'probabilities.json', stage(root, 'fields')).read_bytes())
        targets = stage(parent, 'targets')
        signed(parent, 'authorized.json', targets)
        if saved is not None and any(saved[k] != v for k, v in header.items()):
            raise ValueError('Different 221 scores or timing')
    sites = {}
    for site in SITES:
        bank_path = signed(parent, f'full/{site}_bank.json', original)
        bank = json.loads(bank_path.read_bytes())
        if (digest(bank_path) != authorized['banks']['full'][site] or bank['methods'] != registration['methods']['full']):
            raise ValueError('Different parent forecasts')
        signed(parent, f'full/{site}.json', inputs, original)
        files, batches = participants(parent / 'full', site, bank['entries'])
        keys = [path.stem for path in files]

        def forecasts():
            for path in files:
                signed(parent, 'full/calibration/' + path.name, inputs, original)
                signed(parent, 'full/final/' + path.name, original)
                sample = issue.calibration(path)
                early = issue.read(signed(root, 'initial/' + path.name, initial), sample, digest(path))
                _, cdf = load_forecast(parent / 'full', path, bank, protocol=214)
                joint = issue.extend(early, sample['y'], bank['methods'], cdf)
                del cdf
                checksum = sha256(joint.tobytes()).hexdigest()
                if prepare:
                    yield path.stem, checksum
                else:
                    if frozen[site][path.stem] != checksum:
                        raise ValueError('Joint distribution changed')
                    path_y = signed(parent, 'full/outcomes/' + path.name, targets)
                    yield joint, outcome(path_y, sample)
                print(path.stem, flush=True)

        if prepare:
            sites[site] = dict(forecasts())
        elif saved is None:
            sites[site] = score.measure(names, keys, batches, forecasts())
        else:
            sites[site] = audit.replay(names, keys, batches, forecasts(), saved['sites'][site])
    if prepare:
        return sites
    decisions = decision(sites)
    if saved is not None and any(saved[k] != v for k, v in decisions.items()):
        raise ValueError('Different pass decision')
    return dict(**header, **decisions, sites=sites)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('parent', type=Path)
    cli.add_argument('phase', choices=('prepare', 'score', 'audit'))
    args = cli.parse_args()
    output = args.root / 'scores.json.gz'
    if args.phase == 'prepare':
        record(args.root / 'probabilities.json', evaluate(args.root, args.parent, prepare=True))
    elif args.phase == 'score':
        report = evaluate(args.root, args.parent)
        raw = json.dumps(report, allow_nan=False, separators=(',', ':')).encode()
        with output.open('xb') as stream:
            stream.write(gzip.compress(raw, mtime=0))
    else:
        with gzip.open(output) as stream:
            replay = evaluate(args.root, args.parent, saved=json.load(stream))
        record(args.root / 'replay.json', dict(**replay, score_sha256=digest(output)))
