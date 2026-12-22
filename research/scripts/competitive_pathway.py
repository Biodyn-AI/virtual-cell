"""Use curated human pathways to predict a new genetic perturbation without a matched donor response."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from competitive_crispri import dump, load
from competitive_crispri_conditioned import normalize_gram, pathways, weights
from competitive_expanded import partition
from competitive_expanded_inputs import save
from competitive_identity import rank, normalize
from competitive_pluripotent_inputs import feng
from competitive_specificity import paired_excess


def pathway_similarity(memberships, rows):
    selected = memberships[rows]
    gram = (selected @ selected.T).toarray()
    scale = np.sqrt(np.maximum(gram.diagonal(), 1e-12))
    return gram / (scale[:, None] * scale[None, :])


def ridge_weights(kernel, train, query, ridge):
    return weights(kernel, train, query, ridge, np.eye(len(train)))


def fit(scratch, expanded, reactome, results):
    original = load(results / 'competitive_crispri_genome_frozen.json.gz')
    registry = load(results / 'competitive_expanded_split.json')
    earlier = load(results / 'competitive_identity_frozen.json.gz')
    source = pathways(reactome, original['genes'])
    position = {g: i for i, g in enumerate(original['genes'])}
    excluded = set(original['targets'] + registry['targets'] + sum(earlier['cohorts'], []))
    all_genes = registry['genes']
    has = np.asarray(source.getnnz(axis=1)).ravel() > 0
    eligible = [g for g in all_genes if g not in excluded and has[position[g]]]
    test = sorted(eligible, key=lambda t: hashlib.sha256(('pathway-forecast-01/' + t).encode()).digest())[
        :600
    ]
    tr, train_y = partition(expanded / 'development.npz', registry, registry['splits']['development'])
    val, val_y = partition(expanded / 'validation.npz', registry, registry['splits']['validation'])
    names = tr + val + test
    if len(test) < 600 or len(set(names)) != len(names):
        raise ValueError('The fresh validation and test rosters must be complete and disjoint')
    finite = np.isfinite(train_y).all(axis=0) & np.isfinite(val_y).all(axis=0)
    output = finite & ~np.isin(all_genes, registry['targets'] + test)
    training = np.arange(len(tr))
    queries = np.arange(len(tr), len(names))
    genes_map = {g: i for i, g in enumerate(all_genes)}
    # Only earlier recipient perturbations enter a target's RNA-based feature vector.
    # No matched knockdown signature is used for a new intervention in any cell.
    response = normalize_gram(np.nan_to_num(train_y[:, [genes_map[g] for g in names]].T))
    prior = pathway_similarity(source, [position[t] for t in names])
    shuffle = np.random.default_rng(34014).permutation(len(names))
    permuted = prior[np.ix_(shuffle, shuffle)]
    families = {
        'pathway': prior,
        'expression': response,
        'mixed': 0.5 * (prior + response),
        'mostly_expression': 0.2 * prior + 0.8 * response,
        'randomized_pathways': permuted,
    }
    mean = np.nanmean(train_y, axis=0)
    mean = np.nan_to_num(mean)
    truth = np.nan_to_num(train_y - mean)
    val_centered = val_y[:, output] - mean[output]
    scores = {}
    predictions = {}

    def consider(family, rule, coef):
        # Learn scalar units on validation. Positive scalar multiplication leaves the
        # matching correlations unchanged, and the development mean defines zero effect here.
        estimate = coef @ truth
        valid = estimate[: len(val), output]
        advantage = float(paired_excess(val_centered, valid).mean())
        scales = (0.1, 0.25, 0.5, 1.0)
        losses = [float(np.mean(np.abs(val_centered - a * valid))) for a in scales]
        gain = scales[int(np.argmin(losses))]
        if family not in scores or advantage > scores[family]['validation']:
            scores[family] = dict(rule=rule, validation=advantage, gain=gain, validation_mae=min(losses))
            predictions[family] = (mean + gain * estimate[len(val) :]).astype(np.float32)

    for family, kernel in families.items():
        for penalty in (0.1, 1.0, 10.0):
            consider(family, 'ridge_' + str(penalty), ridge_weights(kernel, training, queries, penalty))
    neighbor = prior[np.ix_(queries, training)].copy()
    for count in (3, 10, 30):
        threshold = np.sort(neighbor, axis=1)[:, -count:]
        w = np.where(neighbor >= threshold[:, :1], neighbor, 0.0)
        normalizer = w.sum(axis=1, keepdims=True)
        w = np.divide(w, normalizer, out=np.ones_like(w) / len(tr), where=normalizer > 0)
        consider('pathway_neighbors', 'neighbors_' + str(count), w)
    winner = max(
        ('expression', 'pathway', 'mixed', 'mostly_expression', 'pathway_neighbors'),
        key=lambda k: scores[k]['validation'],
    )
    predictions['selected'] = predictions[winner]
    predictions['mean'] = np.broadcast_to(mean, (len(test), len(mean))).astype(np.float32)
    predictions['zero'] = np.zeros_like(predictions['mean'])
    predictions.update(targets=np.asarray(test), genes=np.asarray(all_genes))
    path = scratch / 'pathway_bank.npz'
    np.savez_compressed(path, **predictions)
    dump(
        results / 'competitive_pathway_frozen.json.gz',
        dict(
            targets=test,
            development=tr,
            validation=val,
            selected=winner,
            choices=scores,
            pool=len(eligible),
            output_genes=np.flatnonzero(output).tolist(),
            bank_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            coverage=dict(
                development=sum(bool(has[position[t]]) for t in tr),
                validation=sum(bool(has[position[t]]) for t in val),
            ),
        ),
    )
    print('selected', winner, len(test), int(output.sum()), scores, flush=True)


def evaluate(scratch, expanded, atlas, results):
    model = load(results / 'competitive_pathway_frozen.json.gz')
    comparator = load(results / 'competitive_pathway_reference_frozen.json.gz')
    registry = load(results / 'competitive_expanded_split.json')
    path = scratch / 'observed.npz'
    hold = model['targets']
    if not path.exists():
        save(path, hold, registry['genes'], feng(atlas, 'GenomeWideScreen', hold, registry['genes']))
    names, y = partition(path, registry, hold)
    with np.load(expanded / 'development.npz') as dev:
        mean = np.nanmean(dev['effect'].astype(float), axis=0)
    mask = np.array(model['output_genes'])
    mask = mask[np.isfinite(y[:, mask]).all(axis=0)]
    truth = y[:, mask]
    mean = mean[mask].astype(np.float32).astype(float)
    at = [hold.index(t) for t in names]
    scores = {}
    rows = {}
    for filename, expected, prefix in [
        ('pathway_bank.npz', model['bank_sha256'], ''),
        ('reference.npz', comparator.get('bank_sha256') or comparator['sha256'], 'ref_'),
    ]:
        bank = scratch / filename
        if hashlib.sha256(bank.read_bytes()).hexdigest() != expected:
            raise ValueError('Predictions differ from registration')
        with np.load(bank) as b:
            if b['targets'].tolist() != hold or b['genes'].tolist() != registry['genes']:
                raise ValueError('Candidate axes differ')
            for key in b.files:
                if key in ('targets', 'genes'):
                    continue
                p = b[key][at][:, mask].astype(float)
                if not np.isfinite(p).all():
                    raise ValueError('Incomplete forecast')
                excess = paired_excess(truth - mean, p - mean)
                mae = np.mean(np.abs(truth - p), axis=1)
                ranks = rank(normalize(truth - mean) @ normalize(p - mean).T)
                rows[prefix + key] = np.stack([excess, mae], axis=1)
                scores[prefix + key] = dict(
                    pairing_advantage=float(excess.mean()),
                    mae=float(mae.mean()),
                    median_rank=float(np.median(ranks)),
                    first=int((ranks == 1).sum()),
                )
    draws = np.random.default_rng(5825).integers(len(names), size=(5000, len(names)))
    for key, diffs in rows.items():
        scores[key]['paired_interval'] = np.quantile(
            (rows['selected'] - diffs)[draws].mean(axis=1), [0.025, 0.975], axis=0
        ).tolist()
    dump(
        results / 'competitive_pathway_scores.json.gz',
        dict(
            scores=scores,
            targets=names,
            genes=len(mask),
            primary='pairing_advantage',
            compared_on=model['bank_sha256'],
            reference_on=comparator.get('bank_sha256') or comparator['sha256'],
        ),
    )
    print(
        len(names),
        len(mask),
        [
            (k, round(v['pairing_advantage'], 4), round(v['mae'], 5), v['median_rank'])
            for k, v in scores.items()
        ],
        flush=True,
    )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'score'))
    for k in ('scratch', 'expanded', 'source', 'results'):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    a.scratch.mkdir(parents=True, exist_ok=True)
    if a.stage == 'freeze':
        fit(a.scratch, a.expanded, a.source, a.results)
    else:
        evaluate(a.scratch, a.expanded, a.source, a.results)
