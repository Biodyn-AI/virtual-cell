"""Reproduce the two family 212 primaries and the full HCC sensitivity from sealed packets."""
import argparse
import gzip
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np

from scripts.repeat_panel_replay import GRID, columns, conventional, donor, intervals
from scripts.repeat_reserve_replay import WEIGHT_HASH, coefficients, expand
from scripts.repeat_surface_data import TARGETS
from scripts.repeat_surface_replay import check

PRIMARY = ['Chongqing', 'HCC']
SECONDARY = ['HCC_all']
NOMINEE = 'antibody'
ALPHA = .05/(212*213)
POPULATION = ['stable_5', 'stable_bag_5', 'spectrum_5', 'spectrum_bag_5', 'large_mean_5',
              'stable', 'stable_bag', 'spectrum', 'spectrum_bag', 'context', 'short_context',
              'large_mean', 'starting_mean', 'population']


def field(names, weights):
    """Keep the former nominee eligible in every midpoint, plus the 4,655 historical blends."""
    if (names[106:120] != POPULATION or names[-1] != NOMINEE or len(set(names)) != len(names)
            or any('+' in k or k.startswith('uk:') for k in names)):
        raise ValueError('Incorrect single-model field')
    base = columns(names)
    index = {name:i for i, name in enumerate(base[:-1])}
    pairs = []
    for pair, weight in weights.items():
        a, b = pair.split('+')
        if pair not in index or index[b] >= 97 or not 0 <= weight <= 1:
            raise ValueError('Ineligible historical mixture')
        pairs.append((index[a], index[pair], index[b]))
    methods = base[:-1] + ['uk:'+pair for pair in weights] + [NOMINEE]
    return methods, (np.array(pairs).T, np.asarray(list(weights.values())))


def banks(root, report):
    auth = json.loads((root/'authorized.json').read_bytes())
    issued = json.loads((root/'issued.json').read_bytes())
    manifest = (root/'issued.sha256').read_bytes()
    if (report['protocol'] != 212 or report['nominee'] != NOMINEE or report['grid'] != GRID.tolist()
            or report['markers'] != list(TARGETS) or report['coefficients_sha256'] != WEIGHT_HASH
            or report['primary_sites'] != PRIMARY or report['secondary_sites'] != SECONDARY
            or set(report['sites']) != set(PRIMARY+SECONDARY) or set(auth['banks']) != set(PRIMARY)
            or auth != report['authorization'] or issued != report['issued'] or not manifest.strip()
            or issued['release'] != sha256(manifest).hexdigest()):
        raise ValueError('Incorrect protocol, issuance or authorization')
    for row in manifest.decode().splitlines():
        digest, name = row.split('  ', 1)
        with (root/name).open('rb') as stream:
            if file_digest(stream, 'sha256').hexdigest() != digest:
                raise ValueError('Changed issued artifact')

    registered = {}
    for site in PRIMARY:
        raw = (root/f'{site}_bank.json').read_bytes()
        roster = json.loads((root/f'{site}.json').read_bytes())
        donors, bank = roster['donors'], json.loads(raw)
        keys = sorted(donors)
        pools = {str(d['pool']).strip() for d in donors.values()}
        if (sha256(raw).hexdigest() != auth['banks'][site] or roster['site'] != site
                or bank['nominee'] != NOMINEE or keys != sorted(bank['entries']) or len(keys) < 15
                or any(old['methods'] != bank['methods'] for old in registered.values())
                or len(pools) != len(keys) or any(p.lower() in ('', 'none', 'nan') for p in pools)
                or any(not key.startswith(site+'-') for key in keys)):
            raise ValueError('Changed bank, methods, participants or processing groups')
        for folder in ('calibration', 'final', 'outcomes'):
            if sorted(p.stem for p in (root/folder).glob(site+'-*.npz')) != keys:
                raise ValueError('Incomplete participant packets')
        for key in keys:
            if sha256((root/'calibration'/(key+'.npz')).read_bytes()).hexdigest() != donors[key]['calibration_sha256']:
                raise ValueError('Changed calibration packet')
        groups = {site:keys}
        if site == 'HCC':
            if any(not isinstance(d.get('trial'), bool) for d in donors.values()):
                raise ValueError('Ambiguous HCC trial status')
            trial = [key for key in keys if donors[key]['trial']]
            if len(trial) < 2 or report['claim_eligible_by_size'] is not (len(trial) >= 15):
                raise ValueError('Wrong HCC eligibility')
            groups = {'HCC':trial, 'HCC_all':keys}
        for label, chosen in groups.items():
            saved = report['sites'][label]
            if saved['donors'] != chosen or saved['pools'] != [donors[k]['pool'] for k in chosen]:
                raise ValueError('Wrong primary or sensitivity roster')
            registered[label] = bank
    return registered


def serial(delta):
    # Shift to the support minimum, ensuring that every exponential is in [0,1].
    n, m = delta.shape
    scale, low = delta.std(0).clip(1e-12), delta.min(0)
    shifted = (low-delta)/scale
    best = low.copy()
    for tilt in np.geomspace(.05, 100, 96):
        bound = np.log(ALPHA/m)/n - np.log(np.exp(tilt*shifted).mean(0))
        best = np.maximum(best, low + bound*scale/tilt)
    return float(best.min())


def verify(loss, names, expected, draws=65536, *, detailed=False):
    """Resample paired differences directly, reselecting the best rival in every draw."""
    delta = loss[:, :-1]-loss[:, [-1]]
    n, m = delta.shape
    if expected['serial_alpha'] != ALPHA or expected['seed'] != 212 or expected['draws'] != draws:
        raise ValueError('Incorrect resampling parameters')
    fixed = expected.get('every_fixed_rival', {})
    if detailed and set(fixed) != set(names[:-1]):
        raise ValueError('Incomplete fixed comparisons')
    mean = loss.mean(0)
    best = int(mean[:-1].argmin())
    gain = mean[best]-mean[-1]
    frequency = np.random.default_rng(212).multinomial(n, [1/n]*n, draws)/n
    margin = np.full(draws, np.inf)
    for start in range(0, m, 32):
        block = frequency @ delta[:, start:start+32]
        margin = np.minimum(margin, block.min(1))
        if detailed:
            limits = intervals(block)
            for j in range(block.shape[1]):
                k = start+j
                check(dict(loss=mean[k], gain=mean[k]-mean[-1],
                           **{key:values[j] for key, values in limits.items()}), fixed[names[k]])
    denominator = margin + frequency @ loss[:, -1]
    omitted = (delta.sum(0)-delta).min(1)/(n-1)
    actual = dict(donors=n, competitors=m, seed=212, draws=draws, winner=names[best],
                  rank=1+int((mean < mean[-1]).sum()), loss=mean[-1], rival_loss=mean[best],
                  gain=gain, percent=100*gain/mean[best], **intervals(margin),
                  percent_uncertainty=intervals(100*margin/denominator) if denominator.min()>0 else None,
                  serial_alpha=ALPHA, serial_bootstrap_lower=serial(delta), leave_one_gain=omitted.tolist(),
                  donor_gains_vs_point_rival=delta[:, best].tolist())
    check(actual, expected)
    return actual


def compare(saved, names, methods, extra, rows, draws=65536, marker_draws=8192):
    if saved['methods'] != methods or set(saved['by_marker']) != set(TARGETS):
        raise ValueError('Wrong method or marker order')
    base, medians, shuffles, above = map(np.array, zip(*rows))
    markers = expand(base, extra)
    scores = markers.mean(1)
    arrays = dict(scores=scores, marker_scores=markers, median_errors=medians,
                  shuffle_scores=shuffles, grid_overflow=above)
    if any(v.shape != np.shape(saved[k]) for k, v in arrays.items()):
        raise ValueError('Inconsistent score dimensions')
    check(arrays, saved)
    public, indices = conventional(names, methods)
    panels = dict(primary=(scores, methods), unweighted=(base.mean(1), columns(names)),
                  single=(scores[:, [*range(len(names)-1), -1]], names),
                  conventional=(scores[:, indices], public), median_singles=(medians, names),
                  assignment=(np.c_[shuffles.mean(1), scores[:, -1]], ['random', NOMINEE]))
    checks = {k:verify(*pair, saved[k], draws, detailed=k in ('primary', 'median_singles'))
              for k, pair in panels.items()}
    p = (1 + (shuffles.mean(0) <= scores[:, -1].mean()).sum())/1001
    checks['assignment']['permutation_p'] = float(p)
    check(checks['assignment'], saved['assignment'])
    checks['by_marker'] = {t:verify(markers[:, j], methods, saved['by_marker'][t], marker_draws)
                           for j, t in enumerate(TARGETS)}
    return dict(**checks, max_absolute_deltas={k:float(np.abs(a-saved[k]).max()) for k, a in arrays.items()},
                grid_overflow_by_marker=above.sum(0).tolist())


def replay(root, payload):
    report = json.loads(gzip.decompress(payload))
    registered = banks(root, report)
    names = registered['Chongqing']['methods']
    methods, extra = field(names, coefficients(names[:120]))
    digest = sha256(payload).hexdigest()
    sites = {}
    for label, bank in registered.items():
        physical = label.removesuffix('_all')
        saved = report['sites'][label]
        # Restart the sequence for each analysis, including the overlapping HCC sensitivity.
        rng = np.random.default_rng(20261214212)
        rows = (donor(root, key, bank, rng) for key in saved['donors'])
        sites[label] = compare(saved, names, methods, extra, rows)
        sites[label].update(score_sha256=digest, bank_sha256=report['authorization']['banks'][physical])
        print(label, 'verified all participant scores and paired intervals', flush=True)
    return dict(protocol=212, nominee=NOMINEE, coefficients_sha256=WEIGHT_HASH, score_sha256=digest,
                primary_sites=PRIMARY, secondary_sites=SECONDARY, sites=sites,
                claim_eligible_by_size=report['claim_eligible_by_size'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('score_gz', type=Path)
    parser.add_argument('audit_json', type=Path)
    args = parser.parse_args()
    audit = replay(args.root, args.score_gz.read_bytes())
    encoded = json.dumps(audit, indent=2, allow_nan=False)+'\n'
    if not args.audit_json.exists():
        with args.audit_json.open('x') as stream:
            stream.write(encoded)
    elif args.audit_json.read_text() != encoded:
        raise ValueError('Existing verification report differs')
