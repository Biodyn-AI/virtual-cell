"""Study 828. Cross-assay development using existing, previously evaluated studies."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from scripts import systems_serum_split as split
from scripts.systems_serum_reader import BASE, REPO, receipt
from vhcell.systems_response_basis import profile


ROOT = BASE / '2026-12-19-systems-polysome-input'
NOMINEE = 'attenuated_residual'
LABELS = ['zero', 'input', 'half_input', 'attenuated', 'ridge', 'direct_tree',
          'input_residual', 'without_atlas', NOMINEE]
SEED = 828
PANELS = ('NYU', 'MontrealC', 'Brown', 'Leuven', 'MontrealD')
SCALES = (.1, 1.)
TASKS = ('polysome', 'redistribution')


def packet(raw, k):
    """Materialize only the three visible libraries, in one rotation."""
    if (raw.ndim != 4 or raw.shape[1:3] != (2, 2) or raw.shape[3] not in (2, 3, 4)
            or not 0 <= k < raw.shape[3]):
        raise ValueError('Invalid rotation or assay dimensions')
    return np.column_stack((raw[:, 0, 0, k], raw[:, 0, 1, k], raw[:, 1, 0, k]))


def assay(visible, groups, q):
    if (visible.shape != (len(groups), 3) or q not in SCALES
            or set(groups) != set(range(4)) or not np.isfinite(visible).all()
            or np.min(visible) < 0):
        raise ValueError('Invalid input libraries')
    features = np.empty((len(groups), 10))
    for k in range(4):
        test = groups == k
        scale = split._scale(visible[~test])
        levels = np.log2(1 + visible / (q * scale))
        control, poly, exposed = levels.T
        change = exposed - control
        # Use fixed abundance bins. Very sparse bins fall back to the training median.
        bins = np.digitize((control + exposed) / 2, [.25, .75, 1.5, 2.5, 4., 6., 8.])
        typical = np.full(len(levels), np.median(np.abs(change[~test])))
        for j in np.unique(bins[test]):
            train = (bins == j) & ~test
            if train.sum() >= 32:
                typical[bins == j] = np.median(np.abs(change[train]))
        typical = np.maximum(typical, .02)
        attenuated = change**3 / (change**2 + typical**2)
        features[test] = np.column_stack((levels, change, control - poly, visible > 0,
                                         typical, attenuated))[test]
    return features


def outcomes(raw, groups, q):
    """Only historical training and scoring may use this function."""
    if (raw.ndim != 4 or raw.shape[:3] != (len(groups), 2, 2)
            or raw.shape[-1] not in (2, 3, 4) or set(groups) != set(range(4))
            or q not in SCALES or not np.isfinite(raw).all() or raw.min() < 0):
        raise ValueError('Invalid scoring libraries')
    target = np.empty((len(raw), raw.shape[-1], 2))
    reference = np.empty_like(target)
    for k in range(4):
        test = groups == k
        scale = split._scale(raw[~test])
        labels, ref = split._target(raw[test], scale, q)
        target[test] = np.stack((labels['poly'], labels['y']), axis=-1)
        p = np.log2(1 + raw[test, :, 1] / (q * scale[:, 1]))
        reference[test] = np.stack((p[:, 1] - p[:, 0], ref), axis=-1)
    return target, reference


def mixtures(labels, estimates):
    names, columns = labels.copy(), list(np.moveaxis(estimates, -1, 0))
    outside = [name != NOMINEE for name in labels]
    for i, left in enumerate(labels):
        for j in range(i + 1, len(labels)):
            for a in (.25, .5, .75):
                names.append(f'{int(100*a)}%:{left}+{labels[j]}')
                columns.append(a * columns[i] + (1 - a) * columns[j])
                outside.append(outside[i] and outside[j])
    return names, np.stack(columns, -1), np.array(outside)


def gains(losses, nominee, rivals):
    best = losses[:, rivals].min(1)
    if np.any(best <= 0):
        raise ValueError('Relative gain undefined for perfect rival')
    return 100 * (1 - losses[:, nominee] / best)


def assess(labels, estimates, target, reference, chromosome):
    names, forecasts, outside = mixtures(labels, estimates)
    names.append('reference')
    errors = np.abs(np.concatenate((forecasts, reference[..., None]), axis=-1)
                    - target[..., None]).mean(1)
    if len(set(names)) != len(names) or not np.isfinite(errors).all():
        raise ValueError('Invalid forecasts')
    chrom, group = np.unique(chromosome, return_inverse=True)
    counts = np.bincount(group)
    totals = np.zeros((len(chrom), len(names)))
    np.add.at(totals, group, errors)
    point = totals.sum(0) / len(target)
    omissions = (totals.sum(0) - totals) / (len(target) - counts[:, None])
    weights = np.random.default_rng(SEED).multinomial(
        len(chrom), np.ones(len(chrom)) / len(chrom), size=16384)
    boot = (weights @ totals) / (weights @ counts)[:, None]
    nominee = names.index(NOMINEE)
    fields = {k: [names.index(k)] for k in ('zero', 'input', 'reference', 'without_atlas')}
    fields.update(singles=[i for i in range(len(labels)) if i != nominee],
                  separate=np.flatnonzero(outside),
                  all=[i for i in range(len(names) - 1) if i != nominee])
    report = {}
    for field, rivals in fields.items():
        best = rivals[np.argmin(point[rivals])]
        low, high = np.quantile(gains(boot, nominee, rivals), [.00625, .99375])
        omit = gains(omissions, nominee, rivals)
        gain = gains(point[None, :], nominee, rivals)[0]
        report[field] = dict(best=names[best], gain=gain, lower=low, upper=high,
                             omissions=dict(zip(map(str, chrom), omit, strict=True)),
                             pass_site=bool(min(low, gain, min(omit)) > 0))
    return dict(mae=dict(zip(names, point, strict=True)), comparisons=report,
                genes=len(target), rotations=target.shape[1], chromosomes=chrom.tolist(),
                chromosome_sizes=counts.tolist(), absolute_error_sums=totals.tolist())


def predictors(packets, groups, q, bio):
    return np.stack([np.column_stack((assay(visible, groups, q), bio))
                     for visible in packets], axis=1)


def forecast(x, y, weights, query):
    def tree(ncol, anchor=None):
        correction = y if anchor is None else y - x[:, anchor]
        reg = XGBRegressor(n_estimators=120, max_depth=5, learning_rate=.075,
                           objective='reg:absoluteerror', tree_method='hist',
                           random_state=SEED, n_jobs=1)
        reg.fit(x[:, :ncol], correction, sample_weight=weights)
        estimate = reg.predict(query[:, :ncol])
        return estimate if anchor is None else estimate + query[:, anchor]

    scaler = StandardScaler().fit(x, sample_weight=weights)
    ridge = Ridge(alpha=100.).fit(scaler.transform(x), y, sample_weight=weights)
    d = query[:, 3]
    return np.column_stack((np.zeros(len(query)), d, .5 * d, query[:, 9],
                            ridge.predict(scaler.transform(query)),
                            tree(18), tree(18, 3), tree(10, 9), tree(18, 9)))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, record):
    with path.open('x') as out:
        json.dump(record, out, indent=2, allow_nan=False)
        out.write('\n')


def public():
    from scripts import systems_serum_roster as roster
    from scripts.systems_redistribution_profiles import INPUTS
    from scripts.systems_promoters_issue import inventory

    genes = roster.reference()
    folder = BASE / '2026-12-18-systems-cell-profiles/issued'
    pin, name = INPUTS['cell-profiles']
    with np.load(inventory(folder, pin, [name])[name], allow_pickle=False) as table:
        np.testing.assert_array_equal(table['genes'], genes.genes)
        stats = np.column_stack([profile(table[k])[0] for k in ('cell', 'tissue')])
    return np.array(genes.chromosome), np.nan_to_num(stats, nan=-1.)


def acquire(site):
    from scripts.systems_redistribution_blind_inputs import SITES, SOURCE
    from scripts.systems_redistribution_nested import read

    task = 'drug' if site in SITES['drug'] else 'state'
    folder = BASE / ('2026-12-18-systems-redistribution-external-' + task) / 'issued'
    note = receipt(folder / 'issued.json', SOURCE[task][1])
    path = folder / (site + '.npz')
    axis, raw = read(path, note['files'][path.name])
    if raw.shape[-1] != SITES[task][site] or note['synthetic'] is not False:
        raise ValueError('Different source')
    return axis, raw


def release(root):
    root.mkdir()
    pins = {}
    for site in PANELS:
        axis, raw = acquire(site)
        path = root / (site + '.npz')
        visible = np.stack([packet(raw, k) for k in range(raw.shape[-1])])
        np.savez_compressed(path, axis=axis, visible=visible)
        pins[path.name] = digest(path)
    write(root / 'released.json', pins)
    return digest(root / 'released.json')


def history(q, chrom, atlas):
    from scripts.systems_redistribution_nested import INPUTS, PANELS as SOURCES, read

    features, targets, weights = [], [], []
    for tag, site, scale in SOURCES.values():
        if scale != q:
            continue
        folder, pin = INPUTS[tag]
        note = receipt(folder / 'issued.json', pin)
        path = folder / (site + '.npz')
        axis, raw = read(path, note['files'][path.name])
        groups = split.split_axis(chrom[axis])
        x = predictors([packet(raw, k) for k in range(raw.shape[3])], groups, q, atlas[axis])
        y, _ = outcomes(raw, groups, q)
        features.append(x.reshape(-1, 18))
        targets.append(y.reshape(-1, 2))
        weights.append(np.full(len(features[-1]), 1. / len(features[-1])))
    if len(features) != 6:
        raise ValueError('Expected six historical acquisitions')
    w = np.concatenate(weights)
    return np.vstack(features), np.vstack(targets), w / w.mean()


def issue(root, pin):
    manifest = receipt(root / 'released.json', pin)
    folder = root / 'issued'
    folder.mkdir()
    chrom, atlas = public()
    files = {}
    for q in SCALES:
        x, y, w = history(q, chrom, atlas)
        queries = {}
        for site in PANELS:
            path = root / (site + '.npz')
            if digest(path) != manifest[path.name]:
                raise ValueError('Changed packet')
            with np.load(path, allow_pickle=False) as source:
                axis = source['axis']
                groups = split.split_axis(chrom[axis])
                queries[site] = predictors(source['visible'], groups, q, atlas[axis])
        all_queries = np.vstack([v.reshape(-1, 18) for v in queries.values()])
        for j, task in enumerate(TASKS):
            print('Fitting', q, task, len(x), len(all_queries), flush=True)
            bank = forecast(x, y[:, j], w, all_queries)
            if bank.shape != (len(all_queries), len(LABELS)) or not np.isfinite(bank).all():
                raise ValueError('Invalid fitted estimates')
            start = 0
            for site, query in queries.items():
                shape = query.shape[:2]
                stop = start + np.prod(shape)
                path = folder / f'{site}_{task}_{q}.npy'
                np.save(path, bank[start:stop].reshape(*shape, -1), allow_pickle=False)
                files[path.name] = digest(path)
                start = stop
    write(folder / 'issued.json', dict(files=files, release=pin, labels=LABELS))
    return digest(folder / 'issued.json')


def score(root, pin):
    folder = root / 'issued'
    note = receipt(folder / 'issued.json', pin)
    visible = receipt(root / 'released.json', note['release'])
    chrom, _ = public()
    if note['labels'] != LABELS or len(note['files']) != len(PANELS)*len(TASKS)*len(SCALES):
        raise ValueError('Incomplete release')
    for name, checksum in note['files'].items():
        if digest(folder / name) != checksum:
            raise ValueError('Changed prediction')
    scores = {}
    for site in PANELS:
        axis, raw = acquire(site)
        path = root / (site + '.npz')
        if digest(path) != visible[path.name]:
            raise ValueError('Changed packet')
        with np.load(path, allow_pickle=False) as source:
            np.testing.assert_array_equal(axis, source['axis'])
            for k in range(raw.shape[-1]):
                np.testing.assert_array_equal(packet(raw, k), source['visible'][k])
        for q in SCALES:
            target, ref = outcomes(raw, split.split_axis(chrom[axis]), q)
            for j, task in enumerate(TASKS):
                key = f'{site}_{task}_{q}'
                path = folder / (key + '.npy')
                if digest(path) != note['files'][path.name]:
                    raise ValueError('Changed estimate order')
                report = assess(LABELS, np.load(path, allow_pickle=False),
                                target[..., j], ref[..., j], chrom[axis])
                scores[key] = report
                print(key, report['comparisons']['all']['gain'], flush=True)
    write(root / 'scores.json', dict(forecasts=pin, panels=scores))
    return digest(root / 'scores.json')


if __name__ == '__main__':
    mode, output, lock = sys.argv[1:]
    root = Path(output).resolve()
    if mode == 'release':
        lines = (ROOT / 'program.sha256').read_text().splitlines()
        if digest(ROOT / 'program.sha256') != lock:
            raise ValueError('Program lock mismatch')
        for line in lines:
            checksum, name = line.split('  ', 1)
            if digest(REPO / name) != checksum:
                raise ValueError('Changed dependency')
        print(release(root))
    elif mode == 'issue':
        print(issue(root, lock))
    elif mode == 'score':
        print(score(root, lock))
    else:
        raise ValueError(mode)
