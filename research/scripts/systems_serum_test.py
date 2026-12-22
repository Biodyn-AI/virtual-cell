"""Study 760. Separate enrollment, conditional estimation and sealed assessment."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
from urllib.request import build_opener, HTTPRedirectHandler, Request

import numpy as np
import scipy
import sklearn
import xgboost

from scripts import systems_polysomes_context as old
from scripts import systems_serum_baselines as baselines
from scripts import systems_serum_fixture as fixture
from scripts import systems_serum_posterior as posterior
from scripts import systems_serum_programs as programs
from scripts import systems_serum_reader as reader
from scripts import systems_serum_roster as roster
from scripts import systems_serum_score as scorer
from scripts import systems_serum_split as split
from scripts.systems_promoters_score import normal_pressure
from scripts.systems_serum_reader import BASE, REPO, require

PLAN = 'docs/repeat_systems_serum_test_plan.md'
ROOT = BASE/'2026-12-18-systems-serum-test'
PRIVATE = BASE/'2026-12-18-systems-serum-frozen-data'
PREVIOUS = 'results/systems_polysomes_context_lock.json'
REHEARSAL = 'results/systems_serum_posterior_rehearsal.json'
SITES = tuple(reader.REPS)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, doc):
    with path.open('x') as out:
        print(json.dumps(doc, allow_nan=False, indent=2), file=out)
    return sha(path)


def inventory(root):
    return {p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*')) if p.is_file()}


def verify(root, files):
    for key, pin in files.items():
        require(sha(reader.safe(root, key)) == pin, 'Altered inventory member')


def methods():
    prior = reader.receipt(REPO/PREVIOUS, '2451d932be65ac6b95024e805728b0ce5663290432ced8e0a22a815972c46b11')['methods']
    new = reader.receipt(REPO/REHEARSAL, '8c57b51fd3f4081697e432b3e62253fbb3ee7cbfaa70b193dd4d394711a8bf23')['sessions']
    require(len(prior) == 146 and new[0]['labels'] == new[1]['labels'], 'Method drift')
    return prior + new[0]['labels']


def families(labels):
    require(len(set(labels)) == len(labels) == 161 and labels == methods(), 'Unexpected estimate order')
    return dict(earlier=labels[:146], supervised=labels[115:146],
                new=labels[146:], external=labels[:115])


def panels(synthetic):
    scales = [('primary', .1)] if synthetic else [('primary', .1), ('sensitivity', 1.)]
    return {site+'_'+name:(site, q) for name, q in scales for site in SITES}


def runtime():
    return dict(python=platform.python_version(), machine=platform.machine(),
                numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                xgboost=xgboost.__version__)


def inputs():
    files = {PLAN, PREVIOUS, REHEARSAL, reader.MAPPING, 'results/systems_serum_programs.json'}
    # Bind the imported local dependency graph, including helper and score modules.
    for mod in tuple(sys.modules.values()):
        source = getattr(mod, '__file__', None)
        if source and source.endswith('.py') and Path(source).resolve().is_relative_to(REPO):
            files.add(str(Path(source).resolve().relative_to(REPO)))
    files.update(str(f.relative_to(REPO)) for pattern in
                 ('docs/repeat_systems_serum_*_plan.md', 'tests/test_systems_serum*.py')
                 for f in REPO.glob(pattern))
    archives = {reader.DESIGN, *(str(path.relative_to(BASE)) for path in roster.PINS)}
    for folder, (_, name) in old.INPUTS.items():
        archives.update('2026-12-18-systems-'+folder+'/issued/'+key for key in ('issued.json', name))
    for folder, names in [('atlas', ['metadata.npz','transcription.npz','pathways.npz','gpr.npz']),
                          ('serum-programs', ['programs.npz'])]:
        archives.update('2026-12-18-systems-'+folder+'/issued/'+key for key in ['issued.json', *names])
    return dict(study=760, sites=list(SITES), protocol=sha(REPO/PLAN), runtime=runtime(),
                methods=methods(), families=families(methods()), settings=panels(False),
                files={k:sha(REPO/k) for k in sorted(files)},
                archives={k:sha(BASE/k) for k in sorted(archives)})


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError('Acquisition must stay at the original URL')


def fetch(url):
    require(any(url in site for site in reader.specification().values()), 'Unknown source')
    time.sleep(.5)
    request = Request(url, headers={'Accept-Encoding':'identity', 'User-Agent':'VirtualCell-study760/1'})
    return build_opener(NoRedirect()).open(request, timeout=180)


def enroll(packets, dest, synthetic):
    public = {s:{key:p[key] for key in roster.FIELDS} for s, p in packets.items()}
    mapping = roster.resolve(public)
    idx = mapping['common']
    if synthetic:
        # Keep the mock fits small, but use every available chromosome.
        chrom = np.asarray(roster.reference().chromosome)[idx]
        take = np.sort(np.concatenate([np.flatnonzero(chrom == c)[:12] for c in np.unique(chrom)]))
    else:
        take = np.arange(len(idx))
    axis = idx[take]
    for site in SITES:
        rows = mapping['rows'][site][take]
        raw = packets[site]['values'][rows]
        with (dest/(site+'.npz')).open('xb') as f:
            np.savez_compressed(f, common=axis, raw=raw, rows=rows)
    return dict(genes=len(axis), coverage=mapping['coverage'], diagnostics=mapping['diagnostics'])


def acquire(synthetic, lock):
    dest = ROOT/'mock' if synthetic else PRIVATE
    require(not dest.exists(), 'Private inputs already exist')
    if synthetic:
        packets = fixture.packets()
        origins = None
        dest.mkdir()
    else:
        preflight(lock)
        payloads, origins = reader.acquire(ROOT/'lock.json', lock, fetch)
        dest.mkdir(mode=0o700)
        for site in SITES:
            folder = dest/site
            folder.mkdir()
            for url, body in payloads[site].items():
                with (folder/url.split('/')[-1]).open('xb') as out:
                    out.write(body)
            saved = {url:(folder/url.split('/')[-1]).read_bytes() for url in payloads[site]}
            require(reader.authenticate(site, saved) == origins['sites'][site], 'Raw replay failed')
        write(dest/'sources.json', origins)
        packets = {site:reader.parse_site(site, payloads[site]) for site in SITES}
    mapping = enroll(packets, dest, synthetic)
    return write(dest/'issued.json', dict(synthetic=synthetic, lock=lock, mapping=mapping,
                                         files=inventory(dest)))


def load_site(source, pin, site, lock, synthetic):
    note = reader.receipt(source/'issued.json', pin)
    require(note['lock'] == lock and note['synthetic'] is synthetic, 'Wrong acquisition')
    key = site+'.npz'
    verify(source, {key:note['files'][key]})
    with np.load(source/key) as packet:
        return packet['common'], packet['raw']


def append(store, estimates, shape):
    for key, matrix in estimates.items():
        require(key not in store and matrix.shape == shape and np.isfinite(matrix).all(),
                'Invalid or duplicate estimate')
        store[key] = matrix


def features(axis):
    priors = old.load_priors(BASE)
    program = programs.load_programs(BASE)
    np.testing.assert_array_equal(priors['genes'], program['genes'])
    np.testing.assert_array_equal(priors['genes'], roster.reference().genes)
    reduced = dict(chromosome=priors['chromosome'][axis],
                   graph=tuple(g[axis] for g in priors['graph']),
                   blocks={k:v[axis] for k, v in priors['blocks'].items()})
    extended = dict(reduced['blocks'], degree=program['degree'][axis], embedding=program['embedding'][axis])
    return reduced, extended, {k:v[axis] for k, v in priors['external'].items()}


def predict(root, name, pin, lock, synthetic):
    site, q = panels(synthetic)[name]
    source = ROOT/'mock' if synthetic else PRIVATE
    axis, raw = load_site(source, pin, site, lock, synthetic)
    normal_pressure()
    prior, extended, external = features(axis)
    chrom = prior['chromosome']
    groups = split.split_axis(chrom)
    shape = (len(axis), raw.shape[-1])
    folder = root/name
    folder.mkdir()
    predictions = {}
    append(predictions, {k:np.broadcast_to(v[:, None], shape) for k, v in external.items()}, shape)
    for driver, predictors in ((baselines, prior), (posterior, extended)):
        for mode in driver.MODES:
            values = driver.run_mode(raw, groups, q, predictors, mode, folder/mode, normal_pressure)
            append(predictions, values, shape)
            print(name, mode, len(predictions), flush=True)
    labels = list(predictions)
    families(labels)
    with (folder/'forecasts.npz').open('xb') as f:
        np.savez_compressed(f, common=axis, groups=groups, chromosome=chrom, labels=labels,
                            predictions=np.stack(list(predictions.values())))
    return write(folder/'issued.json', dict(setting=name, synthetic=synthetic, lock=lock,
                 acquisition=pin, methods=labels, files=inventory(folder)))


def freeze(root, pin, lock, synthetic):
    source = ROOT/'mock' if synthetic else PRIVATE
    acquisition = reader.receipt(source/'issued.json', pin)
    require(acquisition['lock'] == lock and acquisition['synthetic'] is synthetic, 'Wrong inputs')
    verify(source, acquisition['files'])
    receipts = {}
    for key in panels(synthetic):
        folder = root/key
        receipts[key] = sha(folder/'issued.json')
        info = reader.receipt(folder/'issued.json', receipts[key])
        require(info['setting'] == key and info['acquisition'] == pin and info['lock'] == lock
                and info['synthetic'] is synthetic and info['methods'] == methods(), 'Mixed forecasts')
        verify(folder, info['files'])
    return write(root/'frozen.json', dict(lock=lock, acquisition=pin, synthetic=synthetic, panels=receipts))


def answers(raw, groups, q):
    """Assessment only. Reconstruct the four disjoint normalization fits."""
    y = np.full((len(raw), raw.shape[-1]), np.nan)
    reference = np.full_like(y, np.nan)
    for outer in range(4):
        labels = split.score(raw, groups, outer, q)
        idx = labels['indices']
        np.testing.assert_array_equal(idx, np.flatnonzero(groups == outer))
        y[idx] = labels['y']
        reference[idx] = labels['reference']
    require(np.isfinite(y).all() and np.isfinite(reference).all(), 'Missing observations')
    return y, reference


def evaluate(root, frozen):
    issue = reader.receipt(root/'frozen.json', frozen)
    synthetic = issue['synthetic']
    if not synthetic:
        preflight(issue['lock'])
    require(root == ROOT/('synthetic' if synthetic else 'predictions')
            and list(issue['panels']) == list(panels(synthetic)), 'Wrong release or coverage')
    source = ROOT/'mock' if synthetic else PRIVATE
    dest = ROOT/('synthetic-score' if synthetic else 'assessment')
    dest.mkdir()
    reports = {}
    for key, (site, q) in panels(synthetic).items():
        normal_pressure()
        folder = root/key
        info = reader.receipt(folder/'issued.json', issue['panels'][key])
        require(info['setting'] == key and info['acquisition'] == issue['acquisition']
                and info['lock'] == issue['lock'] and info['synthetic'] is synthetic
                and info['methods'] == methods(), 'Inconsistent release')
        verify(folder, info['files'])
        axis, raw = load_site(source, issue['acquisition'], site, issue['lock'], synthetic)
        with np.load(folder/'forecasts.npz') as predictions:
            chrom = predictions['chromosome']
            groups = predictions['groups']
            np.testing.assert_array_equal(axis, predictions['common'])
            np.testing.assert_array_equal(split.split_axis(chrom), groups)
            np.testing.assert_array_equal(predictions['labels'], methods())
            y, ref = answers(raw, groups, q)
            reports[key] = scorer.score(dest/key, predictions['predictions'], y, chrom,
                                        methods(), families(methods()), ref)
            print('Scored', key, reports[key]['rows'], flush=True)
    first, second = [reports[s+'_primary'] for s in SITES]
    decisions = {k:scorer.passes(first, second, k) for k in first['comparisons']}
    return write(dest/'decisions.json', dict(study=760, synthetic=synthetic, frozen=frozen,
                 panels={key:sha(dest/key/'summary.json') for key in reports}, decisions=decisions))


def preflight(lock):
    current = reader.preflight(ROOT/'lock.json', lock)
    require(current['runtime'] == runtime() and current['methods'] == methods()
            and current['protocol'] == sha(REPO/PLAN) and current['study'] == 760
            and current['files'].get('scripts/systems_serum_test.py') == sha(Path(__file__)),
            'Wrong environment, prediction or assessment code')
    return current


def rehearse():
    prepared = inputs()
    write(ROOT/'dry.json', prepared)
    fake = acquire(True, None)
    root = ROOT/'synthetic'
    root.mkdir()
    for setting in panels(True):
        predict(root, setting, fake, None, True)
    frozen = freeze(root, fake, None, True)
    score = evaluate(root, frozen)
    verify(REPO, prepared['files'])
    verify(BASE, prepared['archives'])
    prepared['rehearsal'] = dict(acquisition=fake, forecasts=frozen, scoring=score)
    return write(ROOT/'lock.json', prepared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['rehearse','preflight','acquire','predict','freeze','score'])
    parser.add_argument('--lock')
    parser.add_argument('--pin')
    parser.add_argument('--panel', choices=list(panels(False)))
    args = parser.parse_args()
    if args.stage == 'rehearse':
        return rehearse()
    current = preflight(args.lock)
    if args.stage == 'preflight':
        dry = current['rehearsal']
        require(sha(ROOT/'synthetic-score/decisions.json') == dry['scoring']
                and sha(ROOT/'synthetic/frozen.json') == dry['forecasts']
                and sha(ROOT/'mock/issued.json') == dry['acquisition'], 'Rehearsal drift')
        return args.lock
    root = ROOT/'predictions'
    if args.stage == 'acquire':
        pin = acquire(False, args.lock)
        root.mkdir()
        return pin
    if args.stage == 'predict':
        return predict(root, args.panel, args.pin, args.lock, False)
    if args.stage == 'freeze':
        return freeze(root, args.pin, args.lock, False)
    require(reader.receipt(root/'frozen.json', args.pin)['lock'] == args.lock, 'Wrong lock')
    return evaluate(root, args.pin)


if __name__ == '__main__':
    print(main())
