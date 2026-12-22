"""Predict complete H1 pseudobulk profiles by transferring measured reference effects."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np

from competitive_crispri import DEV, dump, load


CALIBRATE = ('HepG2', 'Jurkat')
SCREENS = (*DEV, *CALIBRATE, 'H1_2025')
LABS = (('K562_gwps', 'RPE1'), ('HCT116_xatlas', 'HEK293T_xatlas'))


def extract(library, screen, genes, targets, labels):
    base = library / screen
    with (base / 'genes.csv').open() as handle:
        entries = defaultdict(list)
        for row in csv.DictReader(handle):
            entries[row['symbol']].append(row)
    gi = [i for i, gene in enumerate(genes) if len(entries[gene]) == 1]
    ix = [int(entries[genes[i]][0]['col']) for i in gi]
    control = np.full(len(genes), np.nan, dtype=np.float32)
    cpm = control.copy()
    control[gi] = [float(entries[genes[i]][0]['ctrl_pb']) for i in gi]
    cpm[gi] = [float(entries[genes[i]][0]['ctrl_mean_cpm']) for i in gi]
    with (base / 'units.csv').open() as handle:
        groups = defaultdict(list)
        for row in csv.DictReader(handle):
            groups[row['target_symbol']].append(row)
    sizes = np.zeros(len(targets), dtype=int)
    out = dict(control=control, cpm=cpm, count=sizes)
    if labels:
        files = {k: np.load(base / (f + '.npy'), mmap_mode='r') for k, f in
                 [('effect', 'pb_effect'), ('half_a', 'pb_half_a'), ('half_b', 'pb_half_b')]}
        out.update({k: np.full((len(targets), len(genes)), np.nan, dtype=np.float32) for k in files})
    for i, target in enumerate(targets):
        units = groups[target]
        pooled = [r for r in units if r['unit_type'] == 'gene_pooled']
        if len(pooled) > 1:
            raise ValueError('Duplicate pooled target ' + target)
        chosen = pooled or [r for r in units if r['unit_type'] == 'construct']
        counts = [int(float(r['n_cells'])) for r in chosen]
        sizes[i] = sum(counts)
        if not labels or sizes[i] < 50:
            continue
        rows = [int(r['row']) for r in chosen]
        for k, matrix in files.items():
            out[k][i, gi] = np.average(matrix[np.ix_(rows, ix)], axis=0, weights=counts)
    return out


def archived_screen(folder, screen, target_axis, requested, labels):
    """Select the same target rows from the archived release as the live-library reader."""
    name = 'H1_held' if screen == 'H1_2025' else screen + '_held'
    positions = {target: i for i, target in enumerate(target_axis)}
    rows = [positions[target] for target in requested]
    with np.load(folder / (name + '.npz'), allow_pickle=False) as stored:
        stock = dict(control=stored['control'], cpm=stored['cpm'], count=stored['count'][rows])
        if labels:
            stock['effect'] = stored['effect'][rows]
    return stock


def transfer_control(effect, donor, recipient):
    """Transfer a source abundance ratio, damping noise where the donor has few counts."""
    base = np.expm1(donor)
    altered = np.maximum(0., np.expm1(effect + donor))
    ratio = np.clip((altered + .1) / (base + .1), 1 / 16, 16)
    return np.log1p(np.expm1(recipient) * ratio) - recipient


def forecasts(stocks, recipient):
    target_ctrl = stocks[recipient]['control']
    source = np.stack([stocks[s]['effect'] for s in DEV])
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'Mean of empty slice')
        original = np.nan_to_num(np.nanmean(source, axis=0))
        effects, projected, noises = [], [], []
        for group in LABS:
            effects.append(np.nanmean([stocks[s]['effect'] for s in group], axis=0))
            projected.append(np.nanmean([transfer_control(stocks[s]['effect'], stocks[s]['control'], target_ctrl)
                                         for s in group], axis=0))
            noises.append(np.nanmean([np.abs(stocks[s]['half_a'] - stocks[s]['half_b']) / 2 for s in group], axis=0))
        equal = np.nan_to_num(np.nanmean(effects, axis=0))
        adjusted = np.nan_to_num(np.nanmean(projected, axis=0))
        noise = np.nan_to_num(np.nanmean(noises, axis=0))
        mean_abs = np.nan_to_num(np.nanmean(np.abs(effects), axis=0))
        common = np.nanmean(original, axis=0)
    # Suppress effects with opposing signs across labs, and small effects below split-half noise.
    concordance = np.divide(np.abs(equal), mean_abs, out=np.zeros_like(equal), where=mean_abs > 0)
    strength = np.abs(equal) / (np.abs(equal) + noise + 1.e-8)
    return dict(zero=np.zeros_like(original), common_response=np.broadcast_to(common, original.shape),
                K562=np.nan_to_num(stocks['K562_gwps']['effect']), donor_mean=original, equal_labs=equal,
                control_adjusted=adjusted, half_adjusted=.5 * (equal + adjusted), shrunk=.5 * adjusted,
                agreement=adjusted * (.25 + .75 * concordance), noise_and_agreement=adjusted * concordance * strength)


def target_metrics(truth, pred, mask):
    y, p = truth[mask], pred[mask]
    if len(y) < 2:
        raise ValueError('Too few measured genes')
    ym, pm = y - y.mean(), p - p.mean()
    denom = np.linalg.norm(ym) * np.linalg.norm(pm)
    return float(np.mean(np.abs(y - p))), float((ym @ pm) / denom) if denom > 0 else 0.


def metrics(stock, p, genes, targets, selected, expressed=True):
    rows = []
    for i in selected:
        if stock['count'][i] < 50:
            continue
        y = stock['effect'][i]
        mask = np.isfinite(y) & (stock['cpm'] >= 1 if expressed else True)
        if targets[i] in genes:
            mask[genes.index(targets[i])] = False
        mae, corr = target_metrics(y, p[i], mask)
        rows.append(dict(target=targets[i], n=int(mask.sum()), mae=mae, correlation=corr))
    return rows


def retrieval(stock, p, genes, targets, selected):
    eligible = [i for i in selected if stock['count'][i] >= 50]
    # All target columns are excluded for both prediction and observation matrices.
    columns = np.isfinite(stock['effect'][eligible]).all(axis=0) & (stock['cpm'] >= 1) & ~np.isin(genes, targets)
    yc = stock['effect'][eligible][:, columns].copy()
    pc = p[eligible][:, columns].copy()
    yc -= yc.mean(axis=1, keepdims=True)
    pc -= pc.mean(axis=1, keepdims=True)
    scores = yc @ pc.T / np.maximum(1e-30, np.linalg.norm(yc, axis=1)[:, None] * np.linalg.norm(pc, axis=1))
    diag = scores.diagonal()[:, None]
    ranks = 1 + (scores > diag + 1e-7).sum(axis=1) + .5 * ((np.abs(scores - diag) <= 1e-7).sum(axis=1) - 1)
    return dict(median_rank=float(np.median(ranks)), mean_rank=float(np.mean(ranks)), top1=float(np.mean(ranks == 1)),
                targets=len(eligible), genes=int(columns.sum()))


def run(stage, library, scratch, results, axis_file):
    folder = scratch / 'genome'
    folder.mkdir(parents=True, exist_ok=True)
    with axis_file.open() as f:
        genes = [row[0] for row in csv.reader(f)]
    if len(genes) != len(set(genes)):
        raise ValueError('Duplicate output axis gene')
    with (library / 'H1_2025/units.csv').open() as f:
        targets = sorted({r['target_symbol'] for r in csv.DictReader(f)})
    narrow = load(results / 'competitive_crispri_frozen.json.gz')['forecasts']['H1_2025']
    primary = [i for i, t in enumerate(targets) if t not in narrow]
    inventory = dict(genes=genes, targets=targets, primary=primary)
    seal = results / 'competitive_crispri_genome_frozen.json.gz'
    if stage == 'freeze':
        stocks = {}
        for screen in SCREENS:
            stock = extract(library, screen, genes, targets, screen != 'H1_2025')
            np.savez_compressed(folder / (screen + '.npz'), **stock)
            stocks[screen] = stock
        calibration = {}
        for screen in CALIBRATE:
            models = forecasts(stocks, screen)
            for name, values in models.items():
                rows = metrics(stocks[screen], values, genes, targets, primary)
                calibration.setdefault(name, []).append(dict(n=len(rows), mae=np.mean([r['mae'] for r in rows]),
                                                             corr=np.mean([r['correlation'] for r in rows])))
        selected = max(calibration, key=lambda k: np.mean([s['corr'] for s in calibration[k]]))
        manifest = {}
        all_predictions = forecasts(stocks, 'H1_2025')
        for name, values in all_predictions.items():
            path = folder / ('prediction_' + name + '.npy')
            np.save(path, values.astype(np.float32, copy=False))
            manifest[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        inventory.update(selected=selected, calibration=calibration, prediction_sha256=manifest,
                         any_donor_targets=int(np.any([stocks[s]['count'] >= 50 for s in DEV], axis=0).sum()),
                         control_sha256=hashlib.sha256((folder / 'H1_2025.npz').read_bytes()).hexdigest())
        dump(seal, inventory)
        print('Frozen', selected, len(genes), len(targets), len(primary), hashlib.sha256(seal.read_bytes()).hexdigest(), flush=True)
    else:
        freeze = load(seal)
        if genes != freeze['genes'] or targets != freeze['targets'] or primary != freeze['primary']:
            raise ValueError('Held axis differs from the sealed axis')
        truth = extract(library, 'H1_2025', genes, targets, True)
        np.savez_compressed(folder / 'H1_held.npz', **truth)
        scores = {}
        for name, checksum in freeze['prediction_sha256'].items():
            path = folder / ('prediction_' + name + '.npy')
            if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
                raise ValueError('Sealed prediction changed')
            values = np.load(path, mmap_mode='r')
            scopes = {}
            for scope, ix, expressed in [('new_targets_expressed', primary, True), ('new_targets_all', primary, False),
                                         ('all_targets_expressed', range(len(targets)), True)]:
                rows = metrics(truth, values, genes, targets, ix, expressed)
                scopes[scope] = dict(mean_mae=float(np.mean([r['mae'] for r in rows])),
                                     mean_corr=float(np.mean([r['correlation'] for r in rows])), per_target=rows)
            scopes['retrieval'] = retrieval(truth, values, genes, targets, primary)
            scores[name] = scopes
            print(name, round(scopes['new_targets_expressed']['mean_mae'], 5),
                  round(scopes['new_targets_expressed']['mean_corr'], 4), scopes['retrieval']['median_rank'], flush=True)
        dump(results / 'competitive_crispri_genome_scores.json.gz', dict(scores=scores, selected=freeze['selected'],
                                                                         frozen_sha256=hashlib.sha256(seal.read_bytes()).hexdigest()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'score'))
    for key in ('library', 'scratch', 'results', 'axis_file'):
        cli.add_argument(key, type=Path)
    opts = cli.parse_args()
    run(opts.stage, opts.library, opts.scratch, opts.results, opts.axis_file)
