"""Validate the same no-donor forecasting rule in a second pluripotent-cell laboratory."""

import argparse
import hashlib
from pathlib import Path
import shutil

import numpy as np

from competitive_crispri import dump, load
from competitive_crispri_conditioned import pathways
from competitive_expanded_inputs import save
from competitive_pathway import evaluate, fit
from competitive_pluripotent_inputs import nour
from predict_competitive_pathway import fit_map, normalized


def prepare(work, expanded, release):
    registry = load(release / 'competitive_expanded_split.json')
    work.mkdir(exist_ok=True, parents=True)
    raw, results = work / 'training', work / 'results'
    raw.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    for name in (
        'competitive_expanded_split.json',
        'competitive_crispri_genome_frozen.json.gz',
        'competitive_identity_frozen.json.gz',
    ):
        shutil.copyfile(release / name, results / name)
    with np.load(expanded / 'source.npz') as source:
        names, genes = source['targets'].tolist(), source['genes'].tolist()
        if names != registry['targets'] or genes != registry['genes']:
            raise ValueError('Original KOLF source axes differ')
        values = source['effect']
        for label in ('development', 'validation'):
            target = registry['splits'][label]
            save(raw / (label + '.npz'), target, genes, values[[names.index(t) for t in target]])


def lock(work, expanded, reactome, release):
    prepare(work, expanded, release)
    results = work / 'results'
    raw = work / 'training'
    fit(work, raw, reactome, results)
    record = load(results / 'competitive_pathway_frozen.json.gz')
    original = load(release / 'competitive_pathway_frozen.json.gz')
    if original['targets'] != record['targets'] or original['output_genes'] != record['output_genes']:
        raise ValueError('The confirmatory targets and readouts must match Feng')
    with np.load(raw / 'development.npz') as dev:
        tr = dev['targets'].tolist()
        truth = dev['effect'].astype(float)
    features = load(results / 'competitive_crispri_genome_frozen.json.gz')['genes']
    pos = {g: i for i, g in enumerate(features)}
    members = pathways(reactome, features)
    recipe = original['choices']['pathway']
    model = fit_map(members, [pos[t] for t in tr], truth, recipe['gain'], float(recipe['rule'].split('_')[1]))
    query = normalized(members[[pos[t] for t in original['targets']]])
    train = normalized(members[model['rows']])
    forecast = model['mean'] + model['gain'] * (
        ((query @ train.T).toarray() - model['kernel_mean']) @ model['alpha']
    )
    target = work / 'pathway_bank.npz'
    with np.load(target) as initial:
        products = {k: initial[k] for k in initial.files}
    np.savez_compressed(target, **products, transferred_feng_rule=forecast.astype(np.float32))
    record['bank_sha256'] = hashlib.sha256(target.read_bytes()).hexdigest()
    record['locked_feng_recipe'] = recipe
    dump(results / 'competitive_pathway_frozen.json.gz', record)
    shutil.copyfile(
        results / 'competitive_pathway_frozen.json.gz', release / 'competitive_pathway_kolf_frozen.json.gz'
    )
    print('KOLF registered', record['selected'], recipe['rule'], len(tr), flush=True)


def score(work, atlas, release):
    results = work / 'results'
    ref = results / 'competitive_pathway_reference_frozen.json.gz'
    if not ref.exists():
        raise ValueError('Missing held-out reference registration')
    shutil.copyfile(ref, release / 'competitive_pathway_kolf_reference_frozen.json.gz')
    model = load(results / 'competitive_pathway_frozen.json.gz')
    genes = load(results / 'competitive_expanded_split.json')['genes']
    save(work / 'observed.npz', model['targets'], genes, nour(atlas, model['targets'], genes))
    evaluate(work, work / 'training', atlas, results)
    shutil.copyfile(
        results / 'competitive_pathway_scores.json.gz', release / 'competitive_pathway_kolf_scores.json.gz'
    )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'score'))
    for k in ('work', 'expanded', 'source', 'release'):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    if a.stage == 'freeze':
        lock(a.work, a.expanded, a.source, a.release)
    else:
        score(a.work, a.source, a.release)
