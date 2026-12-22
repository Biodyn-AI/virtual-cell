"""Score sealed predictions of glucose-derived citrate labeling by donor."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from scripts.repeat_citrate_benchmark import NOMINATED, SITES
from scripts.repeat_citrate_condensation import donor_scores, predict_citrate


def checksum(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read_spectra(root, site, ids, input_zero):
    if site == 'Michigan':
        workbook = root / '41586_2025_9460_MOESM3_ESM.xlsx'
        book = load_workbook(workbook, data_only=True, read_only=True)
        rows = list(book['Patients'].iter_rows(min_row=67, max_row=73, values_only=True))
        assert [row[0] for row in rows] == [f'm+{i}' for i in range(7)]
        raw = [[row[i] for row in rows] for i in ids]
        scale = 100.
    else:
        workbook = root / 'cd-23-1319_supplementary_table_2_suppst2.xlsx'
        book = load_workbook(workbook, data_only=True, read_only=True)
        rows = list(book['13C Glc NSCLC'].iter_rows(min_col=49, max_col=55, values_only=True))
        assert rows[0][0] == 'Citrate' and list(rows[1]) == [f'M+{i}' for i in range(7)]
        raw = [rows[i] for i in ids]
        scale = 1.
    book.close()
    excluded = {}
    observed = np.full((len(ids), 7), np.nan)
    for i, row in enumerate(raw):
        if not all(isinstance(v, (int, float)) for v in row):
            excluded[str(ids[i])] = 'missing channel'
            continue
        values = np.asarray(row) / scale
        assert values[0] == input_zero[i]
        if (not np.isfinite(values).all() or abs(values.sum() - 1) > .05
                or min(values) < -.01 or not 0 <= values[0] <= 1):
            excluded[str(ids[i])] = 'invalid or closure'
            continue
        heavy = np.maximum(values[1:], 0)
        if values[0] < 1 and not heavy.sum():
            excluded[str(ids[i])] = 'unknown heavy shape'
            continue
        observed[i, 0] = values[0]
        observed[i, 1:] = (1 - values[0]) * heavy / max(1e-14, heavy.sum())
    return observed, excluded


def compare(errors, methods, chosen, draws):
    means = errors.mean(axis=0)
    others = np.arange(len(means)) != chosen
    rival = np.flatnonzero(others)[np.argmin(means[others])]
    # Reselect the best competing forecast within each donor bootstrap sample.
    margins, ratios = [], []
    for block in np.array_split(draws, max(1, len(draws) // 256)):
        sample = (block @ errors) / errors.shape[0]
        best = sample[:, others].min(axis=1)
        margins.append(best - sample[:, chosen])
        ratios.append(margins[-1] / np.maximum(best, 1e-14))
    delta = np.concatenate(margins)
    relative = np.concatenate(ratios)
    gain = means[rival] - means[chosen]
    return dict(methods=len(means), rank=int((means < means[chosen]).sum()) + 1,
                mae_tv=means[chosen], best_rival=methods[rival], rival_tv=means[rival],
                gain=gain, relative_gain=gain / max(means[rival], 1e-14),
                interval=np.quantile(delta, [.025, .975]).tolist(),
                simultaneous_interval=np.quantile(delta, [.0125, .9875]).tolist(),
                eight_way_interval=np.quantile(delta, [.003125, .996875]).tolist(),
                relative_interval=np.quantile(relative, [.025, .975]).tolist(),
                margin_over_threshold={str(x): gain - x * means[rival] for x in (0., .02, .05)})


def panel_report(truth, forecasts, donors, methods, n_single):
    loss = .5 * np.abs(forecasts - truth[:, None, :]).sum(axis=2)
    per_donor = donor_scores(loss, donors)
    n = len(per_donor)
    draws = np.random.default_rng(20261214).multinomial(n, np.full(n, 1 / n), size=8192)
    chosen = methods.index(NOMINATED)
    sensitivity = {}
    for tag in ('omit/lactate', 'omit/malate', 'omit/both', 'condensation/0/0/1',
                'prior_channel_risk', 'cell_line_prior_6', 'cell_line_prior_24'):
        paired = per_donor[:, methods.index(tag)] - per_donor[:, chosen]
        sensitivity[tag] = dict(gain=paired.mean(), interval=np.quantile(
            draws @ paired / n, [.025, .975]).tolist())
    strongest = compare(per_donor[:, :n_single], methods[:n_single], chosen, draws)
    full = compare(per_donor, methods, chosen, draws)
    return dict(donors=n, fragments=len(truth), candidate=NOMINATED, singles=strongest, with_pairs=full,
                mean_tv=dict(zip(methods, per_donor.mean(axis=0))), paired=sensitivity,
                donors_better_than_single_leader=int((per_donor[:, chosen] <
                                                      per_donor[:, methods.index(strongest['best_rival'])]).sum()))


def identity_test(x, donors, truth, fit):
    rng = np.random.default_rng(20261215)
    groups = np.unique(donors)
    # Choose another donor uniformly, then one of their specimens uniformly.
    by_group = [np.flatnonzero(donors == key) for key in groups]
    own = np.searchsorted(groups, donors)
    targets = rng.integers(0, len(groups) - 1, (1000, len(x)))
    targets += targets >= own
    swaps = np.empty_like(targets)
    for i, rows in enumerate(by_group):
        swaps[targets == i] = rng.choice(rows, (targets == i).sum())
    assert np.all(donors[swaps] != donors)
    predictions = []
    for chunk in np.array_split(swaps, 20):
        q = x[chunk]
        q[:, :, 9] = x[:, 9]
        values = predict_citrate(fit, q.reshape(-1, 10)).reshape(len(chunk), len(x), 7)
        predictions.append(.5 * np.abs(values - truth).sum(axis=2))
    losses = donor_scores(np.concatenate(predictions).T, donors).mean(axis=0)
    matched = donor_scores(.5 * np.abs(predict_citrate(fit, x) - truth).sum(axis=1), donors).mean()
    return dict(matched=matched, median_other_donor=np.median(losses), draws=len(losses),
                better_or_equal=int((losses <= matched).sum()),
                central_95pct=np.quantile(losses, [.025, .975]).tolist())


def evaluate(root, site, frozen):
    issued = root / f'{site}_issued.npz'
    if checksum(issued) != frozen[site]['sha256']:
        raise ValueError('Forecast file changed')
    with np.load(issued) as z, np.load(root / f'{site}_inputs.npz') as inputs:
        ids = z['ids']
        np.testing.assert_equal(ids, inputs['ids'])
        x, donors, kind = inputs['x'], z['donors'], z['kind']
        names = z['methods'].tolist()
        pairs = z['pairs']
        predictions = np.concatenate([z['singles'], z['blends']], axis=1)
    methods = names + [names[i] + ' + ' + names[j] for i, j in pairs]
    truth, omitted = read_spectra(root, site, ids, x[:, -1])
    np.savez_compressed(root / f'{site}_observed.npz', truth=truth, ids=ids)
    eligible = np.isfinite(truth).all(axis=1)
    report = dict(excluded_late=omitted, early=json.loads((root / f'{site}_eligibility.json').read_text()))
    for role, mask in [('all', eligible), ('normal', eligible & (kind == 'normal')),
                       ('tumor', eligible & (kind == 'tumor'))]:
        report[role] = panel_report(truth[mask], predictions[mask], donors[mask], methods, len(names))
    fit = json.loads((root / 'model.json').read_text())
    report['identity'] = identity_test(x[eligible], donors[eligible], truth[eligible], fit)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    folder = args.directory
    seal = json.loads((folder / 'issued.json').read_text())
    recovery = json.loads((folder / 'issued_recovery.json').read_text())
    archived = Path(recovery['snapshot']) / 'data'
    assert checksum(archived / 'release.sha256') == recovery['release']
    for name in ('issued.json', '41586_2025_9460_MOESM3_ESM.xlsx',
                 'cd-23-1319_supplementary_table_2_suppst2.xlsx', 'model.json'):
        assert checksum(folder / name) == checksum(archived / name)
    summary = dict(issued=seal, recovery=recovery, sites={})
    for site in SITES:
        report = evaluate(folder, site, seal)
        print(site, report['all']['donors'], report['all']['singles'], report['all']['with_pairs'],
              report['identity'], flush=True)
        summary['sites'][site] = report
    args.output.write_bytes(gzip.compress((json.dumps(summary, allow_nan=False) + '\n').encode(), mtime=0))
