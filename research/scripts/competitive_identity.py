"""Identify a perturbation by matching RNA profiles across two human iPSC assays."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from competitive_crispri import dump, load
from competitive_expanded import partition
from competitive_expanded_inputs import save
from competitive_pluripotent_inputs import feng, nour


def rank(similarity):
    diagonal = np.diag(similarity)[:, None]
    tied = np.isclose(similarity, diagonal, rtol=1e-6, atol=1e-8)
    return 1 + ((similarity > diagonal) & ~tied).sum(axis=1) + 0.5 * (tied.sum(axis=1) - 1)


def normalize(matrix):
    matrix = matrix - matrix.mean(axis=1, keepdims=True)
    return matrix / np.maximum(1.0e-12, np.linalg.norm(matrix, axis=1, keepdims=True))


def whiten(training):
    # Sample-space SVD avoids constructing a gene-by-gene covariance matrix.
    eig, u = np.linalg.eigh(training @ training.T)
    count = min(64, training.shape[1], len(training) - 1)
    eig, u = eig[-count:][::-1], u[:, -count:][:, ::-1]
    sig = np.sqrt(np.maximum(eig, 1.0e-10))
    axes = (training.T @ u) / sig
    ridge = 0.1 * np.mean(sig**2)
    return axes / np.sqrt(sig**2 + ridge)


def fit_space(x, y):
    xm, ym = x.mean(axis=0), y.mean(axis=0)
    xs, ys = np.maximum(0.01, x.std(axis=0)) ** 0.5, np.maximum(0.005, y.std(axis=0)) ** 0.5
    tx, ty = (x - xm) / xs, (y - ym) / ys
    cov = (tx * ty).sum(axis=0)
    corr = cov / np.maximum(1.0e-10, np.linalg.norm(tx, axis=0) * np.linalg.norm(ty, axis=0))
    # A floor limits overconfidence in signs estimated from noisy development interventions.
    gene_weight = np.sqrt(np.maximum(0.02, 0.03 + corr))
    a, b = whiten(tx), whiten(ty)
    left, strength, right = np.linalg.svd((tx @ a).T @ (ty @ b), full_matrices=False)
    return dict(
        xm=xm,
        ym=ym,
        xs=xs,
        ys=ys,
        gene_weight=gene_weight,
        xaxis=(a @ left) * np.sqrt(strength),
        yaxis=(b @ right.T) * np.sqrt(strength),
    )


def similarities(model, source, measured):
    tx = (source - model['xm']) / model['xs']
    ty = (measured - model['ym']) / model['ys']
    scores = {
        'raw': normalize(measured) @ normalize(source).T,
        'centered': normalize(measured - model['ym']) @ normalize(source - model['xm']).T,
        'standardized': normalize(ty) @ normalize(tx).T,
    }
    reliability = model['gene_weight']
    direct = normalize(ty * reliability) @ normalize(tx * reliability).T
    scores['gene_agreement'] = direct
    xp, yp = tx @ model['xaxis'], ty @ model['yaxis']
    for n in (8, 16, 32, 64):
        latent = normalize(yp[:, :n]) @ normalize(xp[:, :n]).T
        scores['cca_' + str(n)] = latent
        # Similarities from a few latent factors have a larger null variance. Scale by
        # dimension to keep their contributions comparable on a one-query rank.
        for amount in (0.25, 0.5):
            scale = np.sqrt(min(n, xp.shape[1]) / tx.shape[1])
            scores[f'blend_{n}_{amount}'] = (1 - amount) * direct + amount * scale * latent
    return scores


def with_background(base, background):
    out = dict(base)
    for k, matrix in base.items():
        candidates = background[k]
        # Correct for signatures that score highly against many unrelated training profiles.
        cutoff = min(10, len(candidates))
        busy = np.partition(candidates, -cutoff, axis=0)[-cutoff:].mean(axis=0)
        out['local_' + k] = matrix - 0.5 * busy
    return out


def anonymous_scores(model, method, candidates, background, expression):
    """Match a single measured profile to a candidate panel, using development-only background."""
    if (
        expression.ndim != 1
        or expression.shape[0] != candidates.shape[1]
        or not np.isfinite(expression).all()
    ):
        raise ValueError('Supply one finite expression value per registered gene')
    if method == 'local_centered':
        source = normalize(candidates - model['xm'])
        match = normalize(expression[None, :] - model['ym']) @ source.T
        negatives = normalize(background - model['ym']) @ source.T
        k = min(10, len(background))
        return (match - 0.5 * np.partition(negatives, -k, axis=0)[-k:].mean(axis=0))[0]
    return with_background(
        similarities(model, candidates, expression[None, :]), similarities(model, candidates, background)
    )[method][0]


def fresh_roster(atlas, previous, old):
    pool = set(atlas).intersection(previous['genes']) - set(previous['targets']) - set(old['targets'])
    roster = sorted(pool, key=lambda g: hashlib.sha256(('expanded-identity-01/' + g).encode()).digest())[:800]
    if len(roster) != 800:
        raise ValueError('Too few unexamined targets')
    return roster


def register_and_fit(scratch, expanded, atlas, results):
    reg = load(results / 'competitive_expanded_split.json')
    old = load(results / 'competitive_crispri_genome_frozen.json.gz')
    fresh = fresh_roster(load(atlas / 'nour_meta.json')['perts'], reg, old)
    genes = reg['genes']
    names, x = partition(expanded / 'source.npz', reg, reg['targets'])
    train, y = partition(expanded / 'development.npz', reg, reg['splits']['development'])
    val, vy = partition(expanded / 'validation.npz', reg, reg['splits']['validation'])
    mask = ~np.isin(genes, reg['targets'] + fresh) & np.isfinite(y).all(axis=0) & np.isfinite(vy).all(axis=0)
    x = x[:, mask]
    y, vy = y[:, mask], vy[:, mask]
    xtrain = x[[names.index(t) for t in train]]
    xv = x[[names.index(t) for t in val]]
    model = fit_space(xtrain, y)
    new_source = nour(atlas, fresh, np.asarray(genes)[mask].tolist()).astype(float)
    if not np.isfinite(new_source).all():
        raise ValueError('Incomplete registered source')
    raw = similarities(model, xv, vy)
    calibrated = with_background(raw, similarities(model, xv, y))
    scores = {}
    for key, sim in calibrated.items():
        ranks = rank(sim)
        scores[key] = [float(np.mean(1 - (ranks - 1) / (len(val) - 1))), float(np.mean(1 / ranks))]
    best = max(scores, key=scores.get)
    best_simple = max(('raw', 'centered', 'standardized', 'gene_agreement'), key=scores.get)
    best_cca = max((k for k in scores if k.startswith('cca_')), key=scores.get)
    bank = scratch / 'identity_fit.npz'
    np.savez_compressed(
        bank, **model, background=y, source=new_source, genes=np.asarray(genes)[mask], targets=fresh
    )
    dump(
        results / 'competitive_identity_frozen.json.gz',
        dict(
            chosen=best,
            simple=best_simple,
            cca=best_cca,
            validation=scores,
            cohorts=[fresh[:400], fresh[400:]],
            genes=int(mask.sum()),
            bank_sha256=hashlib.sha256(bank.read_bytes()).hexdigest(),
        ),
    )
    print('frozen', best, best_simple, best_cca, len(train), len(val), int(mask.sum()), flush=True)


def score(scratch, atlas, results):
    seal = load(results / 'competitive_identity_frozen.json.gz')
    bank = scratch / 'identity_fit.npz'
    if hashlib.sha256(bank.read_bytes()).hexdigest() != seal['bank_sha256']:
        raise ValueError('Parameters differ from frozen version')
    with np.load(bank) as store:
        model = {k: store[k] for k in ('xm', 'ym', 'xs', 'ys', 'gene_weight', 'xaxis', 'yaxis')}
        genes, targets = store['genes'].tolist(), store['targets'].tolist()
        reference, backup = store['source'], store['background']
    destination = scratch / 'identity_observed.npz'
    if not destination.exists():
        save(destination, targets, genes, feng(atlas, 'GenomeWideScreen', targets, genes))
    with np.load(destination) as archive:
        names = archive['targets'].tolist()
        if archive['genes'].tolist() != genes or not set(names) <= set(targets):
            raise ValueError('Assay axes differ')
        truth = archive['effect'].astype(float)
    output = []
    for group in seal['cohorts']:
        measured = [n for n in group if n in names]
        y = truth[[names.index(n) for n in measured]]
        # The independently published genome-wide table is dense on its declared assay
        # panel. Require a complete row, rather than imputing held expression from itself.
        complete = np.isfinite(y).all(axis=1)
        names_used = [n for n, take in zip(measured, complete) if take]
        y = y[complete]
        x = reference[[targets.index(n) for n in names_used]]
        pop = len(y)
        methods = with_background(similarities(model, x, y), similarities(model, x, backup))
        scores = {}
        for k, sim in methods.items():
            ranks = rank(sim)
            scores[k] = dict(
                normalized=float(np.mean(1 - (ranks - 1) / (pop - 1))),
                median=float(np.median(ranks)),
                top1=int((ranks == 1).sum()),
                mrr=float(np.mean(1 / ranks)),
                ranks=ranks.tolist(),
            )
        indices = np.random.default_rng(7312).integers(pop, size=(4000, pop))
        winning = np.asarray(scores[seal['chosen']]['ranks'])
        for entry in scores.values():
            delta = (np.asarray(entry['ranks']) - winning) / (pop - 1)
            entry['paired_normalized_interval'] = np.quantile(
                delta[indices].mean(axis=1), [0.025, 0.975]
            ).tolist()
        output.append(dict(measured=len(measured), complete=pop, targets=names_used, scores=scores))
        print(
            pop,
            [
                (k, scores[k]['median'], scores[k]['top1'], round(scores[k]['normalized'], 4))
                for k in dict.fromkeys([seal['chosen'], seal['simple'], seal['cca'], 'raw'])
            ],
            flush=True,
        )
    dump(results / 'competitive_identity_scores.json.gz', dict(cohorts=output, source=seal['bank_sha256']))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'score'))
    for key in ('scratch', 'expanded', 'atlas', 'results'):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    args.scratch.mkdir(exist_ok=True, parents=True)
    if args.stage == 'freeze':
        register_and_fit(args.scratch, args.expanded, args.atlas, args.results)
    else:
        score(args.scratch, args.atlas, args.results)
