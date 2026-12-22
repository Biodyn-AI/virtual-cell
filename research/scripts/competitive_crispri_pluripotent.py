"""Apply the H1-conditioned response model to two separately deposited pluripotent-cell screens."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from competitive_crispri import dump, load
from competitive_crispri_conditioned import RIDGE, RANK, kernels, normalize_gram, static_kernels, weights
from competitive_crispri_genome import extract, target_metrics


SITES = ('nour', 'feng_genome')


def array_file(path, genes, targets):
    with np.load(path, allow_pickle=False) as obj:
        if obj['genes'].tolist() != genes or obj['targets'].tolist() != targets:
            raise ValueError('Pluripotent screen axes do not match')
        return obj['effect'].astype(float)


def kernels_for_site(kd, kp, kh, y_train, genes, targets):
    k = kernels((kd, kp), y_train, genes, targets)
    return dict(cancer=k['donor'], pathways=k['pathways'], recipient=k['recipient'],
                four_source_combined=k['combined'], H1_related=kh, H1_with_cancer=.65 * kh + .35 * kd,
                H1_with_recipient=.6 * kh + .3 * kd + .1 * k['recipient'])


def validation_scores(train, query, y_tr, y_q, input_kernels, eligible):
    a, b = y_tr[:, eligible], y_q[:, eligible]
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    gram, cross = a @ a.T, b @ a.T
    norm = np.linalg.norm(b, axis=1)
    centered = y_tr - y_tr.mean(axis=0)
    _, basis = np.linalg.eigh(centered @ centered.T)
    scores = {}
    for name, kernel in input_kernels.items():
        for rank in RANK:
            v = basis[:, -rank:]
            for penalty in RIDGE:
                w = weights(kernel, train, query, penalty, v @ v.T)
                denom = np.maximum(1e-20, np.sqrt(np.maximum(0., (w @ gram * w).sum(axis=1))) * norm)
                scores[name, rank, penalty] = float(np.mean((w * cross).sum(axis=1) / denom))
    return scores


def scaled_donor(donor, y, train, test, columns):
    # One coefficient only; use the recipient development measurements to align incompatible assay units.
    x, z = donor[train][:, columns], y[:, columns]
    gain = max(0., float(np.sum(x * z) / max(1e-20, np.sum(x * x))))
    return (gain * donor[test]).astype(np.float32), gain


def train_site(raw, splits, site, origin, static, h1_effect, cancer_effect):
    targets, genes = origin['targets'], origin['genes']
    source_digests = {}
    measured = {}
    for key in ('development', 'validation'):
        path = raw / key / (site + '.npz')
        values = array_file(path, genes, targets)
        ids = np.array([targets.index(t) for t in splits[key]])
        if np.isfinite(values[np.setdiff1d(np.arange(len(targets)), ids)]).any():
            raise ValueError('Source partition exposes other target outcomes')
        ids = ids[np.isfinite(values[ids]).sum(axis=1) >= 100]
        measured[key] = ids, values[ids]
        source_digests[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    tr, y0 = measured['development']
    val, vy0 = measured['validation']
    test = [targets.index(t) for t in splits['test']]
    # Select the output axis without reading the test file; preserve the global axis for interoperability.
    available = (np.isfinite(y0).mean(axis=0) >= .9) & (np.isfinite(vy0).mean(axis=0) >= .9)
    y, vy = np.nan_to_num(y0), np.nan_to_num(vy0)
    columns = available & ~np.isin(genes, targets)
    kd, kp, kh = static
    folds = np.array_split(np.random.default_rng(71237).permutation(len(tr)), 5)
    ledger = {}
    for fold in folds:
        part = np.setdiff1d(np.arange(len(tr)), fold)
        bank = kernels_for_site(kd, kp, kh, y[part], genes, targets)
        scores = validation_scores(tr[part], tr[fold], y[part], y[fold], bank, columns)
        for key, value in scores.items():
            ledger.setdefault(key, []).append(value)
    bank = kernels_for_site(kd, kp, kh, y, genes, targets)
    validation = validation_scores(tr, val, y, vy, bank, columns)
    fitted = {name: max((k for k in ledger if k[0] == name), key=lambda k: np.mean(ledger[k])) for name in bank}
    chosen = max(fitted.values(), key=validation.get)
    four = max((fitted[k] for k in ('cancer', 'pathways', 'recipient', 'four_source_combined')), key=validation.get)
    centered = y - y.mean(axis=0)
    _, u = np.linalg.eigh(centered @ centered.T)
    predictions, gains = {}, {}
    for name, key in fitted.items():
        _, rank, reg = key
        v = u[:, -rank:]
        pred = weights(bank[name], tr, test, reg, v @ v.T) @ y
        vpred = weights(bank[name], tr, val, reg, v @ v.T) @ y
        scales = (.25, .5, .75, 1., 1.25)
        gain = min(scales, key=lambda a: np.abs(a * vpred[:, columns] - vy[:, columns]).mean())
        predictions[name] = (gain * pred).astype(np.float32)
        gains[name] = gain
    predictions['prior_mean'] = np.broadcast_to(y.mean(axis=0), (len(test), len(genes))).astype(np.float32)
    predictions['zero'] = np.zeros_like(predictions['prior_mean'])
    for name, vectors in [('direct_H1', h1_effect), ('direct_cancer', cancer_effect)]:
        predictions[name], gains[name] = scaled_donor(vectors, y, tr, test, columns)
    info = dict(chosen=chosen[0], four_source_chosen=four[0], training=len(tr), validation=len(val), test_ids=splits['test'],
                gene_indices=np.flatnonzero(available).tolist(), input_hashes=source_digests, gains=gains,
                choices={k: dict(rank=v[1], ridge=v[2], validation_corr=validation[v]) for k, v in fitted.items()})
    return predictions, info


def score_site(path, truth_folder, genes, targets, info, site):
    if hashlib.sha256(path.read_bytes()).hexdigest() != info['bank_sha256']:
        raise ValueError('Frozen bank has changed')
    truth = array_file(truth_folder / (site + '.npz'), genes, targets)
    eligible = np.zeros(len(genes), dtype=bool)
    eligible[info['gene_indices']] = True
    summary = {}
    with np.load(path) as b:
        for name in b.files:
            records = []
            for i, target in enumerate(info['test_ids']):
                true = truth[targets.index(target)]
                mask = eligible & np.isfinite(true)
                if target in genes:
                    mask[genes.index(target)] = False
                if mask.sum() < 100:
                    continue
                mae, corr = target_metrics(true, b[name][i], mask)
                records.append(dict(target=target, n=int(mask.sum()), mae=mae, correlation=corr))
            summary[name] = dict(mae=float(np.mean([r['mae'] for r in records])),
                                 correlation=float(np.mean([r['correlation'] for r in records])), rows=records)
    return summary


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'score'))
    for key in ('scratch', 'raw', 'library', 'results'):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    origin = load(args.results / 'competitive_crispri_genome_frozen.json.gz')
    genes, targets = origin['genes'], origin['targets']
    seal = args.results / 'competitive_crispri_pluripotent_frozen.json.gz'
    if args.stage == 'freeze':
        splits = load(args.results / 'competitive_pluripotent_split.json')['splits']
        kd, kp, _ = static_kernels(args.scratch, args.scratch / 'genome', genes, targets)
        h1_file = args.scratch / 'H1_anchor.npy'
        if not h1_file.exists():
            obj = extract(args.library, 'H1_2025', genes, targets, True)
            np.save(h1_file, np.nan_to_num(obj['effect']))
        h1 = np.load(h1_file)
        kh = normalize_gram(h1[:, ~np.isin(genes, targets)])
        cancer = np.load(args.scratch / 'genome/prediction_donor_mean.npy')
        reg = {}
        for site in SITES:
            pred, info = train_site(args.raw, splits, site, origin, (kd, kp, kh), h1, cancer)
            bank_path = args.scratch / ('conditioned_' + site + '.npz')
            np.savez_compressed(bank_path, **pred)
            info['bank_sha256'] = hashlib.sha256(bank_path.read_bytes()).hexdigest()
            reg[site] = info
            print(site, info['chosen'], info['training'], info['validation'], info['bank_sha256'], flush=True)
        dump(seal, reg)
        print('Frozen', hashlib.sha256(seal.read_bytes()).hexdigest(), flush=True)
    else:
        frozen = load(seal)
        results = {s: score_site(args.scratch / ('conditioned_' + s + '.npz'), args.raw / 'test',
                                 genes, targets, frozen[s], s) for s in SITES}
        dump(args.results / 'competitive_crispri_pluripotent_scores.json.gz', dict(sites=results,
                                                                                   frozen_sha256=hashlib.sha256(seal.read_bytes()).hexdigest()))
        for s, models in results.items():
            print(s, frozen[s]['chosen'], [(n, round(m['mae'], 4), round(m['correlation'], 4)) for n, m in models.items()], flush=True)
