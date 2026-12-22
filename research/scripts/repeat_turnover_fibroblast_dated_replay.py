"""Reproduce the corrected Copenhagen endpoint and independently replay all point errors."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from repeat_p21_probability109_issue import checked
from repeat_turnover_external_data import digest
from repeat_turnover_fibroblast132_replay import reconstruct, verify_points


def verify(studies, roster_path):
    primary = studies / '2026-12-08-repeat-fibroblast-protein132'
    donor = studies / '2026-12-08-repeat-fibroblast-donor134'
    audit = primary / 'identity_audit'
    roster = json.loads(roster_path.read_text())
    checked(audit / 'dated_roster.json', digest(roster_path))
    expected = json.loads((audit / 'dated_observed.json').read_text())
    table = checked(primary / 'opaque/copenhagen.tsv', roster['source'])
    symbols = json.loads((studies / '2026-12-08-repeat-protein-16h-transfer/gene_identifiers.json').read_text())['symbols']
    with np.load(primary / 'forecasts.npz') as originals:
        genes = originals['ids']
    with table.open(encoding='utf-8-sig', newline='') as source:
        measured, dates = reconstruct(csv.reader(source, delimiter='\t'), genes, roster['groups'], symbols)
    # The source reader sorts raw date strings lexically. The corrected receipt
    # stores cultures in the chronological order fixed in the roster.
    measured = measured[:, [dates.index(day) for day in roster['days']]]
    with np.load(checked(audit / 'dated_observed.npz', expected['outcome'])) as saved:
        np.testing.assert_array_equal(saved['ids'], genes)
        np.testing.assert_array_equal(saved['measured'], measured)
        np.testing.assert_array_equal(saved['physical'], roster['days'])

    harvest = primary / 'outcomes/philadelphia.npz'
    with np.load(checked(harvest, json.loads(harvest.with_suffix('.json').read_text())['output'])) as saved:
        np.testing.assert_array_equal(saved['ids'], genes)
        philadelphia = saved['measured']
    shared = np.isfinite(measured).any(axis=1) & np.isfinite(philadelphia).any(axis=1)
    scopes = {}
    for field, root in [('original', primary), ('supplement', donor)]:
        bank = checked(root / 'forecasts.npz', roster['original_bank' if field == 'original' else 'donor_bank'])
        with np.load(bank) as frozen:
            np.testing.assert_array_equal(frozen['ids'], genes)
            for site, observed in [('dated', measured), ('philadelphia', philadelphia)]:
                for scope, mask in [('all', np.ones(len(genes), bool)), ('joint', shared)]:
                    name = f'{site}_{field}_{scope}'
                    if name == 'philadelphia_original_all':
                        scores = json.loads((primary / 'results.json').read_text())['scopes']['philadelphia_all']['scores']
                    else:
                        scores = json.loads((audit / f'{name}_scores.json').read_text())['scores']
                    actual = verify_points(observed[mask], frozen['values'][mask])
                    expected_scores = [scores['score'][method]['mae'] for method in frozen['names']]
                    np.testing.assert_allclose(actual, expected_scores, rtol=0, atol=1e-12)
                    scopes[name] = dict(methods=len(actual), genes=scores['observed'],
                                        maximum_mae_difference=float(np.max(np.abs(np.array(actual) - expected_scores))))
    return dict(roster=digest(roster_path), dated_endpoint=expected['outcome'], philadelphia_endpoint=digest(harvest),
                verified_dated_values=int(np.isfinite(measured).sum()), jointly_observed=int(shared.sum()), scopes=scopes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('studies', type=Path)
    parser.add_argument('roster', type=Path)
    parser.add_argument('output', type=Path)
    arguments = parser.parse_args()
    arguments.output.write_text(json.dumps(verify(arguments.studies, arguments.roster), indent=2) + '\n')
