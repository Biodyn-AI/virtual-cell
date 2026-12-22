"""H1-conditioned perturbation forecasts using donor response and human pathway similarities."""
import argparse
import csv
import hashlib
from pathlib import Path
import zipfile

import numpy as np
from scipy import sparse

from competitive_crispri import dump, load
from competitive_crispri_genome import archived_screen, extract, metrics


FAMILIES = ('donor', 'pathways', 'recipient', 'donor_recipient', 'combined')
RIDGE = (.1, 1., 5., 20.)
RANK = (5, 15, 45, 150)
ROOTS = {'R-HSA-162582', 'R-HSA-1640170', 'R-HSA-1430728', 'R-HSA-74160', 'R-HSA-392499',
         'R-HSA-8953854', 'R-HSA-73894', 'R-HSA-69306', 'R-HSA-4839726'}


def read_split(folder, targets):
    splits = {}
    for k in ('Training', 'Validation', 'Test'):
        with (folder / f'pert_counts_{k}.csv').open() as f:
            splits[k] = [targets.index(r['target_gene']) for r in csv.DictReader(f)]
    if sorted(sum(splits.values(), [])) != list(range(len(targets))):
        raise ValueError('Official splits must partition the target axis')
    return splits


def normalize_gram(vectors):
    x = np.nan_to_num(vectors, copy=True).astype(float)
    x -= x.mean(axis=0)
    # Adjust only partially for output variance to avoid overweighting low-signal genes.
    x /= np.maximum(np.std(x, axis=0), .01) ** .5
    k = x @ x.T
    diagonal = np.sqrt(np.maximum(k.diagonal(), 1e-12))
    angular = k / (diagonal[:, None] * diagonal[None, :])
    return .5 * angular + .5 * k / max(np.mean(k.diagonal()), 1e-12)


def pathways(folder, genes):
    children = {}
    for row in (folder / 'ReactomePathwaysRelation.txt').read_text().splitlines():
        parent, child = row.split('\t')
        children.setdefault(parent, set()).add(child)
    permitted, stack = set(ROOTS), list(ROOTS)
    while stack:
        new = children.get(stack.pop(), set()) - permitted
        permitted.update(new)
        stack.extend(new)
    index = {g: i for i, g in enumerate(genes)}
    groups = []
    with zipfile.ZipFile(folder / 'ReactomePathways.gmt.zip') as release:
        for row in release.read('ReactomePathways.gmt').decode().splitlines():
            _, pathway, *members = row.split('\t')
            positions = sorted({index[g] for g in members if g in index})
            if pathway in permitted and 5 <= len(positions) <= 400:
                groups.append(positions)
    pairs = [(i, j, 1. / np.sqrt(len(group))) for j, group in enumerate(groups) for i in group]
    rows, cols, values = zip(*pairs)
    return sparse.csr_matrix((values, (rows, cols)), shape=(len(genes), len(groups)))


def static_kernels(folder, genome, genes, targets):
    outputs = ~np.isin(genes, targets)
    mean = np.load(genome / 'prediction_donor_mean.npy', mmap_mode='r')
    core = normalize_gram(mean[:, outputs])
    mapping = pathways(folder, genes)
    scores = (mapping.T @ mean.T).T
    target_path = np.zeros((len(targets), mapping.shape[1]))
    for i, gene in enumerate(targets):
        if gene in genes:
            target_path[i] = mapping[genes.index(gene)].toarray()[0]
    biological = .8 * normalize_gram(scores) + .2 * normalize_gram(target_path)
    return core, biological, mapping.shape[1]


def kernels(static, training_effect, genes, targets):
    donor, pathway = static
    embeddings = np.zeros((len(targets), len(training_effect)))
    for i, t in enumerate(targets):
        if t in genes:
            embeddings[i] = training_effect[:, genes.index(t)]
    received = normalize_gram(embeddings)
    return dict(donor=donor, pathways=pathway, recipient=received, donor_recipient=.7 * donor + .3 * received,
                combined=.45 * donor + .3 * pathway + .25 * received)


def weights(kernel, train, query, penalty, projection):
    ktt = kernel[np.ix_(train, train)]
    kqt = kernel[np.ix_(query, train)]
    center = np.eye(len(train)) - np.ones((len(train), len(train))) / len(train)
    centered = center @ ktt @ center
    query_centered = (kqt - ktt.mean(axis=0)) @ center
    alpha = np.linalg.solve(centered + penalty * np.eye(len(train)), projection)
    return np.ones((len(query), len(train))) / len(train) + query_centered @ alpha @ center


def select_fold(static, train, query, y_train, y_query, genes, targets, columns):
    k = kernels(static, y_train, genes, targets)
    a, b = y_train[:, columns], y_query[:, columns]
    # Precompute the measured dot products to evaluate many candidate maps without re-expanding 18,080 genes.
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    gram, cross = a @ a.T, b @ a.T
    norms = np.linalg.norm(b, axis=1)
    centered = y_train - y_train.mean(axis=0)
    _, basis = np.linalg.eigh(centered @ centered.T)
    scores = {}
    for name, kernel in k.items():
        for rank in RANK:
            vectors = basis[:, -rank:]
            for penalty in RIDGE:
                w = weights(kernel, train, query, penalty, vectors @ vectors.T)
                var = np.maximum(0., np.einsum('ij,ij->i', w @ gram, w))
                corr = (w * cross).sum(axis=1) / np.maximum(1e-20, np.sqrt(var) * norms)
                scores[name, rank, penalty] = float(corr.mean())
    return scores


def train(root, genome, split_folder, library, origin, archived=None):
    targets, genes = origin['targets'], origin['genes']
    splits = read_split(split_folder, targets)
    sets = {}
    for name in ('Training', 'Validation'):
        rows = splits[name]
        names = [targets[i] for i in rows]
        stock = (archived_screen(archived, 'H1_2025', targets, names, True) if archived is not None
                 else extract(library, 'H1_2025', genes, names, True))
        eligible = stock['count'] >= 50
        stock_y = np.nan_to_num(stock['effect'][eligible], nan=0.).astype(float)
        sets[name] = np.array(rows)[eligible], stock_y
    tr, y = sets['Training']
    val, vy = sets['Validation']
    columns = (stock['cpm'] >= 1) & ~np.isin(genes, targets)
    kd, kp, npath = static_kernels(root, genome, genes, targets)
    static = (kd, kp)
    inner = {}
    folds = np.array_split(np.random.default_rng(71237).permutation(len(tr)), 5)
    for fold in folds:
        part = np.setdiff1d(np.arange(len(tr)), fold)
        ledger = select_fold(static, tr[part], tr[fold], y[part], y[fold], genes, targets, columns)
        for key, value in ledger.items():
            inner.setdefault(key, []).append(value)
    all_scores = select_fold(static, tr, val, y, vy, genes, targets, columns)
    choices = {name: max((k for k in inner if k[0] == name), key=lambda k: np.mean(inner[k])) for name in FAMILIES}
    choice = max(choices.values(), key=all_scores.get)
    query = np.asarray(splits['Test'])
    k = kernels(static, y, genes, targets)
    yy = y - y.mean(axis=0)
    _, basis = np.linalg.eigh(yy @ yy.T)
    predictions = {}
    family_metrics = {}
    for name, key in choices.items():
        _, rank, penalty = key
        v = basis[:, -rank:]
        w = weights(k[name], tr, query, penalty, v @ v.T)
        predictions[name] = (w @ y).astype(np.float32)
        family_metrics[name] = dict(rank=rank, ridge=penalty, inner_corr=np.mean(inner[key]), validation_corr=all_scores[key])
    _, rank, penalty = choice
    v = basis[:, -rank:]
    val_pred = weights(k[choice[0]], tr, val, penalty, v @ v.T) @ y
    # A scalar rescales magnitude while preserving the direction and rank of the response.
    losses = {a: float(np.abs(a * val_pred[:, columns] - vy[:, columns]).mean()) for a in (.25, .5, .75, 1., 1.25)}
    gain = min(losses, key=losses.get)
    predictions['selected_scaled'] = (gain * predictions[choice[0]]).astype(np.float32)
    info = dict(selected=choice[0], rank=rank, ridge=penalty, gain=gain, pathway_count=npath, validation_mae=losses,
                family_metrics=family_metrics, test_order=[targets[i] for i in query],
                train_targets=[targets[i] for i in tr], validation_targets=[targets[i] for i in val],
                reactome_sha256=hashlib.sha256((root / 'ReactomePathways.gmt.zip').read_bytes()).hexdigest())
    return predictions, info


def assess(bundle, info, library, origin, reference, archived=None):
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != info['prediction_sha256']:
        raise ValueError('Prediction bank changed')
    genes, test = origin['genes'], info['test_order']
    truth = (archived_screen(archived, 'H1_2025', origin['targets'], test, True) if archived is not None
             else extract(library, 'H1_2025', genes, test, True))
    comparison = load(reference)['scores']['official_100']['linear_other_150']['rows']
    published = {r['target']: r for r in comparison}
    scores = {}
    with np.load(bundle) as bank:
        for name in bank.files:
            rows = metrics(truth, bank[name], genes, test, range(len(test)))
            if any(published[r['target']]['n'] != r['n'] for r in rows):
                raise ValueError('Published-method comparison gene set differs')
            diff = np.array([[r[k] - published[r['target']][k] for k in ('correlation', 'mae')] for r in rows])
            rng = np.random.default_rng(4906)
            ix = rng.integers(0, len(rows), size=(5000, len(rows)))
            scores[name] = dict(rows=rows, correlation=float(np.mean([r['correlation'] for r in rows])),
                                mae=float(np.mean([r['mae'] for r in rows])), paired_minus_liu=diff.mean(axis=0).tolist(),
                                percentile_interval=np.quantile(diff[ix].mean(axis=1), [.025, .975], axis=0).tolist())
            print(name, round(scores[name]['correlation'], 4), round(scores[name]['mae'], 5), flush=True)
    return scores


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'score'))
    for key in ('scratch', 'splits', 'library', 'results'):
        cli.add_argument(key, type=Path)
    cli.add_argument('--archived-screens', type=Path, help='Read the original archived aligned screen arrays')
    opts = cli.parse_args()
    origin = load(opts.results / 'competitive_crispri_genome_frozen.json.gz')
    bundle = opts.scratch / 'conditioned_bank.npz'
    seal = opts.results / 'competitive_crispri_conditioned_frozen.json.gz'
    if opts.stage == 'freeze':
        predictions, info = train(opts.scratch, opts.scratch / 'genome', opts.splits, opts.library, origin, opts.archived_screens)
        np.savez_compressed(bundle, **predictions)
        info['prediction_sha256'] = hashlib.sha256(bundle.read_bytes()).hexdigest()
        dump(seal, info)
        print('Frozen', info['selected'], info['gain'], info['family_metrics'], flush=True)
    else:
        info = load(seal)
        scored = assess(bundle, info, opts.library, origin, opts.results / 'competitive_arc_reference_scores.json.gz', opts.archived_screens)
        dump(opts.results / 'competitive_crispri_conditioned_scores.json.gz', dict(scores=scored, selected=info['selected'],
                                                                                   frozen_sha256=hashlib.sha256(seal.read_bytes()).hexdigest()))
