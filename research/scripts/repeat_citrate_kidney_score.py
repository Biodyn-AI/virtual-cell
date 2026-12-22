"""Score the quarter-weight forecast after checking the renal prediction seal."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from scripts.repeat_citrate_benchmark import NOMINATED
from scripts.repeat_citrate_condensation import donor_scores, predict_citrate
from scripts.repeat_citrate_diagnostics import FOLLOWUP, serial_bounds
from scripts.repeat_citrate_kidney import BOOK, closed_spectrum
from scripts.repeat_citrate_score import checksum, compare


def outcome(raw):
    observed = closed_spectrum(raw)
    if observed is None or not 0 <= raw[0] <= 1:
        return None
    mass = observed[1:].sum()
    if mass == 0 and raw[0] < 1:
        return None
    return np.r_[raw[0], observed[1:] * (1 - raw[0]) / max(mass, 1e-14)]


def panel(errors, names, n_single):
    n = len(errors)
    draws = np.random.default_rng(20261214).multinomial(n, np.full(n, 1 / n), size=8192)
    chosen = names.index(FOLLOWUP)
    summary = dict(donors=n, mean_tv=dict(zip(names, errors.mean(axis=0))))
    singles = range(n_single)
    sets = {
        'singles': singles, 'with_pairs': range(len(names)),
        'outside_grid': [i for i in singles if not names[i].startswith('condensation/')],
        'pretrained': [i for i in singles
                       if names[i].startswith(('TabDPT/', 'kumo_large/', 'tabicl/'))],
        'paired': [names.index(k) for k in (
            'omit/lactate', 'omit/malate', 'omit/both', NOMINATED,
            'condensation/0/0/1', 'prior_channel_risk')],
    }
    for i in sets.pop('paired'):
        sets['paired_' + names[i]] = [i]
    for name, rivals in sets.items():
        ids = [chosen] + [i for i in rivals if i != chosen]
        loss = errors[:, ids]
        report = compare(loss, [names[i] for i in ids], 0, draws)
        margins = loss[:, 1:] - loss[:, :1]
        strongest = margins.mean(axis=0).argmin()
        report['serial_207_bootstrap_enclosure'] = serial_bounds(margins, .05 / (207 * 208))
        report['donors_won'] = int((margins[:, strongest] > 0).sum())
        report['donors_tied'] = int((margins[:, strongest] == 0).sum())
        summary[name] = report
    return summary


def score(root):
    receipt = json.loads((root / 'issued_recovery.json').read_text())
    source = Path(receipt['snapshot']) / 'data'
    assert checksum(source / 'release.sha256') == receipt['release']
    for name in (BOOK, 'model.json', 'Kidney_inputs.npz', 'issued.json', 'Kidney_eligibility.json'):
        assert checksum(root / name) == checksum(source / name)
    seal = json.loads((root / 'issued.json').read_text())
    assert seal['selected'] == FOLLOWUP and seal['serial_index'] == 207
    assert checksum(root / 'Kidney_issued.npz') == seal['Kidney']['sha256']
    with np.load(root / 'Kidney_issued.npz') as bank, np.load(root / 'Kidney_inputs.npz') as inputs:
        for key in ('ids', 'donors', 'kind'):
            np.testing.assert_equal(bank[key], inputs[key])
        ids, donors, kind = bank['ids'], bank['donors'], bank['kind']
        names = bank['methods'].tolist()
        n_single = len(names)
        names += [names[i] + ' + ' + names[j] for i, j in bank['pairs']]
        predicted = np.concatenate([bank['singles'], bank['blends']], axis=1)
        x = inputs['x']
    fit = json.loads((root / 'model.json').read_text())
    np.testing.assert_allclose(predicted[:, names.index(FOLLOWUP)], predict_citrate(fit, x, share_prior=.75))
    book = load_workbook(root / BOOK, read_only=True, data_only=True)
    rows = list(book['Tissue Isotopologues'].iter_rows(min_row=43, max_row=49, values_only=True))
    book.close()
    assert [row[0] for row in rows] == [f'Citrate m+{i}' for i in range(7)]
    truth = np.full((len(ids), 7), np.nan)
    for i, col in enumerate(ids):
        assert rows[0][col] == x[i, 9]
        spectrum = outcome([row[col] for row in rows])
        if spectrum is not None:
            truth[i] = spectrum
    np.savez_compressed(root / 'Kidney_observed.npz', ids=ids, truth=truth)
    eligible = np.isfinite(truth).all(axis=1)
    report = dict(issued=seal, recovery=receipt, excluded_late=ids[~eligible].tolist(),
                  early=json.loads((root / 'Kidney_eligibility.json').read_text()))
    for role in ('all', 'normal', 'tumor'):
        mask = eligible if role == 'all' else eligible & (kind == role)
        loss = .5 * np.abs(predicted[mask] - truth[mask, None, :]).sum(axis=2)
        report[role] = panel(donor_scores(loss, donors[mask]), names, n_single)
        report[role]['specimens'] = int(mask.sum())
        print(role, int(mask.sum()), report[role]['donors'], report[role]['singles'], flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    summary = score(args.directory)
    args.output.write_bytes(gzip.compress((json.dumps(summary, allow_nan=False) + '\n').encode(), mtime=0))
