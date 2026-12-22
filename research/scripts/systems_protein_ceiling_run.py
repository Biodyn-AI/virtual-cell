"""Study 866. Use signed losses from 855 and 845 without individual query answers."""
import csv
import gzip
from itertools import combinations
import json
import sys
import numpy as np
from scripts import systems_protein_ceiling as model
from scripts import systems_protein_regret_run as old
from scripts.five_expected_rank_run import SITES, TARGETS, check, checked, digest, pressure, read

ROOT = old.ROOT.parent / '2026-12-19-systems-protein-ceiling'
ARCHIVE = '39c70b77ead0fd387e36eb7d842c8570a90644b47c3045bc2d97d37c0b10325f'
PIN855 = '0dbc1cde0aec527938e1df2efcff702f78250164cb15f494647f7d17c8e8f9b2'
REPORT = '0f2642188e5c3ea92d0fe9e7b49043251129e8169975a975d152de827e002173'
DRAWS = (16384, 65536)


def banks(labels):
    names, _, groups, previous, added = old.placement(labels)
    refs = np.union1d(groups['references'][groups['references'] < len(labels)], [396])
    check(len(labels) == 397 and len(names) == 236215 and len(refs) == 69
          and labels[-1] == 'regret_joint', 'Historical bank changed')
    return dict(full=np.arange(397), references=refs, earlier=np.arange(371),
                earlier_references=refs[refs < 371]), names, previous, added


def objectives(bank):
    for size in (6, 2, 1):
        yield from combinations(range(6), size)
    if bank == 'references':
        yield from combinations(range(6), 4)


def counts(n, site, size):
    return np.random.default_rng([866, site, size]).multinomial(n, [1 / n] * n, size)


def rivals(panel, site, sampled, sizes):
    """Retain the full field, including the previous nominee, in every draw."""
    n = len(panel)
    total = panel.sum(0)
    omitted = (total[None] - panel) / (n - 1)
    # The signed resampler takes a final nominee column and excludes it.
    augmented = np.column_stack((panel, panel[:, 0]))
    draws = {}
    for size in sizes:
        c = counts(n, site, size)
        draws[size] = sampled(augmented, c)
        rows = np.linspace(0, size - 1, 21, dtype=int)
        direct = ((c[rows] / n) @ panel).min(1)
        np.testing.assert_allclose(draws[size][rows], direct, atol=1e-14, rtol=0.)
    return float(total.min() / n), omitted.min(1), omitted.argmin(1), draws


def intervals(values):
    return {str(p): np.quantile(values, [(100 - p) / 200, (100 + p) / 200]).tolist()
            for p in (95, 97.5, 99.375)}


def sensitivity(cost, best, omitted, draws, plan):
    loss = float(cost.mean())
    omission = (cost.sum() - cost) / (len(cost) - 1)
    gains = {s: 100 * (1 - (plan[s] @ cost) / len(cost) / reference)
             for s, reference in draws.items()}
    row = dict(loss=loss, rival=best, gain=best - loss, percent=100 * (1 - loss / best),
               omissions=(100 * (1 - omission / omitted)).tolist(),
               intervals={k: intervals(v) for k, v in gains.items()})
    return row, gains


def worst(sites, scores, samples):
    """Resample all sites independently, or remove one person at exactly one site."""
    points = [scores[i]['percent'] for i in sites]
    omitted = []
    for i in sites:
        others = [scores[j]['percent'] for j in sites if j != i]
        omitted.extend(min([v, *others]) for v in scores[i]['omissions'])
    both = {n: intervals(np.minimum.reduce([samples[i][n] for i in sites])) for n in samples[0]}
    return dict(percent=min(points), omissions=omitted, intervals=both)


def sources(lock):
    for line in checked(ROOT / 'frozen.sha256', lock).read_text().splitlines():
        pin, name = line.split('  ', 1)
        checked(ROOT / name, pin)
    for name, pin in read(ROOT / 'program.json').items():
        checked(old.prior.REPO / name, pin)
    checked(old.ROOT / 'SHA256SUMS', ARCHIVE)
    before = old.old_receipt()
    after = read(checked(old.ROOT / 'losses.json', PIN855))
    with gzip.open(checked(old.ROOT / 'comparisons.json.gz', REPORT)) as src:
        scores = json.load(src)
    labels = after['labels']
    check(before['labels'] + list(old.model.METHODS) == labels == scores['methods']
          and after['prior'] == old.OLD_LOSSES and scores['losses'] == PIN855
          and scores['verified'] == after['sites'] and list(after['sites']) == SITES
          and list(before['sites']) == SITES, 'Mixed forecasts')
    fields, names, previous, added = banks(labels)
    parts = [(old.recent.ROOT, before, previous), (old.ROOT, after, added)]
    grams, totals = [], []
    for site in SITES:
        points = np.empty((7, len(names)))
        for folder, record, ids in parts:
            path = folder / 'losses' / (site + '_points.npy')
            points[:, ids] = np.load(checked(path, record['sites'][site]['points']))
        for i, marker in enumerate(('all', *TARGETS)):
            check_row = scores['sites'][site][marker]['full']['16384']
            check(abs(points[i, 396] - check_row['loss']) < 2e-14
                  and abs(np.delete(points[i], 396).min() - check_row['rival_loss']) < 2e-14,
                  'Prior published score changed')
        gram, _ = model.products(points[1:], 397)
        grams.append(gram)
        totals.append(points[0])
    return labels, names, fields, parts, np.stack(grams), np.stack(totals)


def optimize(fields, grams, totals):
    normalized = grams / totals.min(1)[:, None, None, None]
    eigen_floor = model.floor(normalized)
    solutions, weights = [], []
    for bank, indices in fields.items():
        subset = normalized[:, :, indices, :][:, :, :, indices]
        for separate in (False, True):
            pressure()
            kind = 'marker' if separate else 'shared'
            for sites in objectives(bank):
                w, alpha, lo, hi = model.optimum(subset[list(sites)], separate, eigen_floor)
                full = np.zeros((6, 397))
                full[:, indices] = w
                bounds = [100 * (1 - hi), 100 * (1 - lo)]
                row = dict(bank=bank, kind=kind, fit=sites, gain_bounds=bounds,
                           dual=alpha.tolist(), weights=[{int(i): float(m[i]) for i in np.flatnonzero(m)}
                                                         for m in full])
                weights.append(full)
                solutions.append(row)
                print('Bounds', bank, kind, sites, bounds, flush=True)
    return solutions, np.stack(weights), eigen_floor


def evaluate(site_id, parts, weights, totals, names):
    site = SITES[site_id]
    arrays = []
    for folder, record, ids in parts:
        source = record['sites'][site]
        path = folder / 'losses' / (site + '.npy')
        x = np.load(checked(path, source['losses']), mmap_mode='r')
        check(x.shape == (source['people'], 6, len(ids)), 'Participant shape differs')
        arrays.append((ids, x))
    n = len(arrays[0][1])
    panel = np.empty((n, len(names)))
    fitted = np.empty((n, len(weights)))
    joined = np.empty((6, len(names)))
    error = 0.
    for j in range(n):
        for ids, x in arrays:
            joined[:, ids] = x[j]
        gram, gap = model.products(joined, 397)
        error = max(error, gap)
        fitted[j] = model.personal(gram, weights)
        panel[j] = joined.mean(0)
    np.testing.assert_allclose(panel.mean(0), totals, rtol=0., atol=2e-14)
    return panel, fitted, error


def record(output, site_id, panel, fitted, error, names, sampler):
    best, omitted, winners, draws = rivals(panel, site_id, sampler, DRAWS)
    path = output / (SITES[site_id] + '.npz')
    with path.open('xb') as f:
        np.savez(f, costs=fitted, omitted=omitted, **{str(s): arr for s, arr in draws.items()})
    info = dict(people=len(panel), best=best, winner=names[panel.mean(0).argmin()],
                omitted=omitted.tolist(), winners=[names[j] for j in winners],
                file=digest(path), quartile_gap=error)
    print('Evaluated', SITES[site_id], best, info['winner'], error, pressure(), flush=True)
    return info, (fitted, best, omitted, draws)


def describe(solutions, evidence):
    plans = [{s: counts(len(raw[0]), i, s) for s in DRAWS} for i, raw in enumerate(evidence)]
    for j, row in enumerate(solutions):
        values = [sensitivity(costs[:, j], best, omitted, draws, plans[i])
                  for i, (costs, best, omitted, draws) in enumerate(evidence)]
        scores, samples = zip(*values)
        row['sites'] = dict(zip(SITES, scores))
        row['objective'] = worst(row['fit'], scores, samples)
        check(abs(row['objective']['percent'] - row['gain_bounds'][0]) < 1e-10,
              'Participant replay disagrees with bound')
        if len(row['fit']) == 4:
            excluded = tuple(i for i in range(6) if i not in row['fit'])
            row['excluded'] = worst(excluded, scores, samples)


def save(output, report):
    path = output / 'bounds.json.gz'
    with path.open('xb') as dest:
        dest.write(gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0))
    with (output / 'summary.csv').open('x') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(['bank', 'weights', 'fit', 'gain_lo_pct', 'gain_hi_pct', 'worst_omission_pct',
                         'worst_site_lower_16384', 'worst_site_lower_65536',
                         'min_site_lower_16384', 'min_site_lower_65536', 'excluded_pct', *SITES])
        for r in report['solutions']:
            objective = r['objective']
            writer.writerow([r['bank'], r['kind'], '+'.join(SITES[i] for i in r['fit']),
                             *r['gain_bounds'], min(objective['omissions']),
                             *[objective['intervals'][s]['97.5'][0] for s in DRAWS],
                             *[min(r['sites'][SITES[i]]['intervals'][s]['97.5'][0] for i in r['fit'])
                               for s in DRAWS], r.get('excluded', {}).get('percent', ''),
                             *[r['sites'][site]['percent'] for site in SITES]])
    return digest(path)


def main(lock):
    pressure()
    labels, names, fields, parts, grams, totals = sources(lock)
    solutions, weights, floor = optimize(fields, grams, totals)
    sampler = old.prior.load_module(old.prior.release('support', 'frozen')('fast.py'),
                                    old.prior.FAST).sampled
    info, evidence = {}, []
    output = ROOT / 'analysis'
    output.mkdir()
    for i, site in enumerate(SITES):
        pressure()
        panel, fitted, gap = evaluate(i, parts, weights, totals[i], names)
        np.testing.assert_allclose(fitted.mean(0), model.personal(grams[i], weights), atol=2e-14, rtol=0.)
        info[site], raw = record(output, i, panel, fitted, gap, names, sampler)
        evidence.append(raw)
        del panel
    check(sum(v['people'] for v in info.values()) == 140 and len(solutions) == 206,
          'Incomplete coverage')
    describe(solutions, evidence)
    report = dict(study=866, lock=lock, labels=labels, targets=TARGETS, field=len(names),
                  bank={k: v.tolist() for k, v in fields.items()}, sites=info, floor=floor,
                  previous=old.OLD_LOSSES, losses=PIN855, comparisons=REPORT, solutions=solutions,
                  peak_bytes=pressure())
    print('Saved', save(output, report), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
