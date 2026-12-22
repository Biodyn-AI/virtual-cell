"""Calibrate transferred RNA profiles in H1 and forecast independently acquired human screens."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from competitive_crispri import DEV, dump, load
from competitive_crispri_genome import extract, forecasts, metrics, retrieval, transfer_control


HELD = ('GWCD4i', 'Tian2021_iN')
FACTORS = (0., .025, .05, .1, .2, .35, .5, .75, 1.)
BACKGROUND = (0., .5, 1.)


def subtract_common(bank, fraction, supported):
    common = np.mean(bank[supported], axis=0)
    return bank - fraction * common


def select(base, stocks, target_list, gene_list, selected):
    truth = stocks['H1_2025']
    supported = np.any([stocks[s]['count'] >= 50 for s in DEV], axis=0)
    precision = {}
    for name in ('donor_mean', 'half_adjusted', 'noise_and_agreement'):
        for fraction in BACKGROUND:
            shaped = subtract_common(base[name], fraction, supported)
            rows = metrics(truth, shaped, gene_list, target_list, selected)
            precision[name, fraction] = float(np.mean([r['correlation'] for r in rows]))
    chosen = max(precision, key=precision.get)
    shaped = subtract_common(base[chosen[0]], chosen[1], supported)
    amplitude = {}
    for factor in FACTORS:
        rows = metrics(truth, factor * shaped, gene_list, target_list, selected)
        amplitude[factor] = float(np.mean([r['mae'] for r in rows]))
    return chosen, min(amplitude, key=amplitude.get), {str(k): v for k, v in precision.items()}, amplitude


def load_arrays(path):
    with np.load(path) as archive:
        return {k: archive[k] for k in archive.files}


def run(stage, library, scratch, results):
    folder = scratch / 'genome'
    previous = load(results / 'competitive_crispri_genome_frozen.json.gz')
    genes, targets = previous['genes'], previous['targets']
    seal = results / 'competitive_crispri_external_frozen.json.gz'
    if stage == 'freeze':
        stocks = {s: load_arrays(folder / (s + '.npz')) for s in DEV}
        stocks['H1_2025'] = load_arrays(folder / 'H1_held.npz')
        base = forecasts(stocks, 'H1_2025')
        chosen, factor, precision, errors = select(base, stocks, targets, genes, previous['primary'])
        supported = np.any([stocks[s]['count'] >= 50 for s in DEV], axis=0)
        del base
        manifest = {}
        for screen in HELD:
            stock = extract(library, screen, genes, targets, False)
            stocks[screen] = stock
            np.savez_compressed(folder / (screen + '_controls.npz'), **stock)
            base = forecasts(stocks, screen)
            base['H1_donor'] = np.nan_to_num(transfer_control(stocks['H1_2025']['effect'], stocks['H1_2025']['control'], stock['control']))
            base['H1_plus_references'] = .5 * (base['H1_donor'] + base['donor_mean'])
            base['fitted_response'] = factor * subtract_common(base[chosen[0]], chosen[1], supported)
            # Fixed attenuation applied to the simplest comparator isolates calibration from model form.
            base['donor_mean_same_scale'] = factor * base['donor_mean']
            paths = {}
            for method in ('zero', 'donor_mean', 'noise_and_agreement', 'K562', 'common_response', 'H1_donor',
                           'H1_plus_references', 'fitted_response', 'donor_mean_same_scale'):
                path = folder / (screen + '_' + method + '.npy')
                np.save(path, base[method].astype(np.float32, copy=False))
                paths[method] = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest[screen] = paths
        dump(seal, dict(selected=list(chosen), factor=factor, development_corr=precision,
                        development_loss=errors, predictions=manifest, parent_sha256=hashlib.sha256(
                            (results / 'competitive_crispri_genome_frozen.json.gz').read_bytes()).hexdigest()))
        print('Frozen', chosen, factor, hashlib.sha256(seal.read_bytes()).hexdigest(), flush=True)
    else:
        locked = load(seal)
        scores = {}
        for screen in HELD:
            truth = extract(library, screen, genes, targets, True)
            np.savez_compressed(folder / (screen + '_held.npz'), **truth)
            excluded = {'CASP3', 'CYCS', 'IGF1R'} if screen == 'Tian2021_iN' else set()
            eligible = [i for i, gene in enumerate(targets) if gene not in excluded]
            records = {}
            for name, checksum in locked['predictions'][screen].items():
                path = folder / (screen + '_' + name + '.npy')
                if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
                    raise ValueError('Forecast checksum mismatch')
                p = np.load(path, mmap_mode='r')
                rows = metrics(truth, p, genes, targets, eligible)
                records[name] = dict(n=len(rows), mae=float(np.mean([r['mae'] for r in rows])),
                                     corr=float(np.mean([r['correlation'] for r in rows])), per_target=rows,
                                     retrieval=retrieval(truth, p, genes, targets, eligible))
            scores[screen] = records
            print(screen, sorted((round(r['mae'], 4), round(r['corr'], 4), k, r['n']) for k, r in records.items()), flush=True)
        dump(results / 'competitive_crispri_external_scores.json.gz', dict(scores=scores,
                                                                          frozen_sha256=hashlib.sha256(seal.read_bytes()).hexdigest()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'score'))
    for k in ('library', 'scratch', 'results'):
        cli.add_argument(k, type=Path)
    args = cli.parse_args()
    run(args.stage, args.library, args.scratch, args.results)
