"""Matched-scope CRISPRi transfer using public reference summaries and native perturbations."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


DEV = ('K562_gwps', 'HCT116_xatlas', 'HEK293T_xatlas', 'RPE1')
HELD = ('H1_2025', 'Tian2021_iN')


def dump(path, obj):
    content = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()
    path.write_bytes(gzip.compress(content, mtime=0) if path.suffix == '.gz' else content)


def load(path):
    content = path.read_bytes()
    return json.loads(gzip.decompress(content) if path.suffix == '.gz' else content)


def source_records(root, screen, panel, targets, include_outcomes):
    base = root / screen
    with (base / 'genes.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['symbol'] in panel]
    by_gene = defaultdict(list)
    for row in rows:
        by_gene[row['symbol']].append(row)
    columns = {g: int(rs[0]['col']) for g, rs in by_gene.items() if len(rs) == 1}
    controls = {g: float(by_gene[g][0]['ctrl_mean_cpm']) for g in columns}
    with (base / 'units.csv').open() as f:
        entries = defaultdict(list)
        for row in csv.DictReader(f):
            if row['target_symbol'] in targets:
                entries[row['target_symbol']].append(row)
    effects = np.load(base / 'lfc.npy', mmap_mode='r') if include_outcomes else None
    records = {}
    for target, units in entries.items():
        pooled = [r for r in units if r['unit_type'] == 'gene_pooled']
        if len(pooled) > 1:
            raise ValueError('Multiple pooled records for ' + target)
        selected = pooled or [r for r in units if r['unit_type'] == 'construct']
        sizes = [int(r['n_cells']) for r in selected]
        if sum(sizes) < 50:
            continue
        ix = [int(r['row']) for r in selected]
        record = dict(n=sum(sizes), source_rows=ix)
        if effects is not None:
            y = np.average(effects[np.ix_(ix, list(columns.values()))], weights=sizes, axis=0)
            record['lfc'] = {g: float(v) for g, v in zip(columns, y) if np.isfinite(v)}
        records[target] = record
    metadata = (base / 'meta.json').read_bytes()
    meta = json.loads(metadata)
    provenance = {key: meta.get(key) for key in ('source', 'cell_line', 'paper', 'platform', 'file_fingerprints')}
    return dict(control_cpm=controls, targets=records, meta=provenance, metadata_sha256=hashlib.sha256(metadata).hexdigest())


def donor_forecasts(screen, target, genes, stocks, native):
    current = stocks[screen]['control_cpm']
    donors = [s for s in DEV if s != screen and target in stocks[s]['targets']]
    if not donors:
        return None
    folds = np.array([[stocks[s]['targets'][target]['lfc'].get(g, np.nan) if stocks[s]['control_cpm'].get(g, 0) >= 1 else np.nan
                       for g in genes] for s in donors])
    trusted = np.isfinite(folds).any(axis=0)
    if not trusted.all():
        raise ValueError('Prediction gene lacks eligible donors')
    context_weights = []
    for donor in donors:
        controls = stocks[donor]['control_cpm']
        shared = sorted(current.keys() & controls.keys())
        distance = np.mean(np.abs(np.log1p([current[g] for g in shared]) - np.log1p([controls[g] for g in shared])))
        context_weights.append(1 / (1 + distance) ** 2)
    w = np.array(context_weights)[:, None] * np.isfinite(folds)
    ref = np.nanmedian(folds, axis=0)
    network = np.array([native[target]['response'][g][1] for g in genes])
    only_target = np.array([np.log2(.2) if target == g else 0. for g in genes])
    return dict(zero=np.zeros_like(ref), target_only=only_target, native=network, donor_median=ref,
                context_weighted=np.nansum(w * folds, axis=0) / w.sum(axis=0))


def prepare(root, native):
    targets = sorted(native)
    panel = set.intersection(*(set(record['response']) for record in native.values()))
    return {s: source_records(root, s, panel, targets, s in DEV) for s in (*DEV, *HELD)}


def model_inputs(screen, target, stocks, native):
    recipient = stocks[screen]['control_cpm']
    acceptable = {g for g, value in recipient.items() if value >= 1}
    available = set()
    for s in DEV:
        if s != screen and target in stocks[s]['targets']:
            available.update(g for g in stocks[s]['targets'][target]['lfc'] if stocks[s]['control_cpm'].get(g, 0) >= 1)
    genes = sorted(acceptable & available & native[target]['response'].keys())
    return genes, donor_forecasts(screen, target, genes, stocks, native) if genes else None


def freeze(stocks, native):
    weights = [(a / 4, b / 4) for a in range(5) for b in range(5 - a)]
    dev_errors = {k: defaultdict(list) for k in weights}
    for screen in DEV:
        for target, data in stocks[screen]['targets'].items():
            genes, methods = model_inputs(screen, target, stocks, native)
            if not methods:
                continue
            ix = [i for i, g in enumerate(genes) if g != target and g in data['lfc']]
            if not ix:
                continue
            truth = [data['lfc'][genes[i]] for i in ix]
            for a, b in weights:
                pred = a * methods['context_weighted'][ix] + b * methods['native'][ix]
                dev_errors[a, b][screen].append(float(np.mean(np.abs(pred - truth))))
    loss = {w: np.mean([np.mean(v) for v in screen.values()]) for w, screen in dev_errors.items()}
    # Deterministic selection prefers a smaller biochemical weight on exact ties.
    best = min(weights, key=lambda w: (loss[w], w[1], w[0]))
    donor_only = min((w for w in weights if w[1] == 0), key=loss.get)
    sealed = {}
    for screen in HELD:
        sealed[screen] = {}
        for target in stocks[screen]['targets']:
            genes, methods = model_inputs(screen, target, stocks, native)
            if methods:
                methods['selected_hybrid'] = best[0] * methods['context_weighted'] + best[1] * methods['native']
                methods['selected_donor_only'] = donor_only[0] * methods['context_weighted']
                sealed[screen][target] = dict(genes=genes, predictions={k: v.tolist() for k, v in methods.items()})
    return dict(development=DEV, weights=dict(hybrid=best, donor_only=donor_only),
                development_mae={str(w): float(v) for w, v in loss.items()}, forecasts=sealed)


def score(holdouts, frozen):
    scores = {}
    for screen, by_target in frozen['forecasts'].items():
        rows = {}
        for target, record in by_target.items():
            y = holdouts[screen]['targets'][target]['lfc']
            genes = record['genes']
            ix = [i for i, g in enumerate(genes) if g != target and g in y]
            truth = np.array([y[genes[i]] for i in ix])
            methods = {}
            for name, all_values in record['predictions'].items():
                p = np.array(all_values)[ix]
                ranking = float(spearmanr(truth, p).statistic) if np.ptp(p) > 0 and np.ptp(truth) > 0 else None
                methods[name] = dict(mae=float(np.mean(np.abs(p - truth))), rho=ranking,
                                     own_error=abs(all_values[genes.index(target)] - y[target]) if target in genes and target in y else None)
            rows[target] = dict(n=len(truth), methods=methods)
        summary = {m: float(np.mean([row['methods'][m]['mae'] for row in rows.values()])) for m in next(iter(rows.values()))['methods']}
        rng = np.random.default_rng(10627)
        paired = [r['methods']['selected_hybrid']['mae'] - r['methods']['selected_donor_only']['mae'] for r in rows.values()]
        interval = np.quantile(np.mean(rng.choice(paired, (5000, len(paired))), axis=1), [.025, .975]).tolist()
        scores[screen] = dict(by_target=rows, downstream_macro_mae=summary, hybrid_minus_donor_interval=interval)
        print(screen, len(rows), sorted((round(v, 4), k) for k, v in summary.items()))
    return scores


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'score'))
    for k in ('library', 'simulations', 'cache', 'results'):
        cli.add_argument(k, type=Path)
    args = cli.parse_args()
    native = {p.stem: load(p) for p in args.simulations.glob('*.json')}
    if not native:
        raise ValueError('No simulated perturbations')
    expected = next(iter(native.values()))
    expected_genes = set(expected['h1_targets']).union(*(p['supported'] for p in expected['challenge_panels'].values()))
    if set(native) != expected_genes:
        raise ValueError('Incomplete intervention roster')
    seal = args.results / 'competitive_crispri_frozen.json.gz'
    if args.stage == 'freeze':
        stocks = prepare(args.library, native)
        dump(args.cache / 'crispri_training_and_controls.json.gz', stocks)
        predictions = freeze(stocks, native)
        dump(seal, predictions)
        print('Frozen', hashlib.sha256(seal.read_bytes()).hexdigest(), predictions['weights'])
    else:
        predictions = load(seal)
        panel = set.intersection(*(set(r['response']) for r in native.values()))
        held = {s: source_records(args.library, s, panel, set(native), True) for s in HELD}
        dump(args.cache / 'crispri_held.json.gz', held)
        dump(args.results / 'competitive_crispri_scores.json.gz', dict(scores=score(held, predictions),
                                                                      frozen_sha256=hashlib.sha256(seal.read_bytes()).hexdigest()))
