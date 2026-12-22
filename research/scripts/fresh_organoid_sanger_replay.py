"""Independently replay Sanger patient MAE, ranks and the matched-baseline contrasts from the publisher's archive."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def audit_table(observed, forecasts):
    """Keep the patient denominator separate for any missing physical measurement."""
    errors = []
    for forecast in forecasts:
        distance = np.abs(np.asarray(observed) - forecast)
        errors.append(np.nansum(distance, axis=1) / np.isfinite(distance).sum(axis=1))
    return np.asarray(errors)


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def patient_alignment(observed, forecast, tissues, samples=9999):
    """Compare the correct pilot with interchangeable pilots inside each tissue."""
    n = len(tissues)
    patient = np.arange(n)
    groups = [np.flatnonzero(tissues == t) for t in np.unique(tissues)]
    exchangeable = [g for g in groups if len(g) > 1]
    distance = np.stack([np.nanmean(abs(row - forecast), axis=1) for row in observed])
    correct = distance[patient, patient].mean()
    rng = np.random.default_rng(20261205)
    assignments = np.broadcast_to(patient, (samples, n)).copy()
    for group in exchangeable:
        # A uniformly random ordering of each fixed group preserves its composition.
        assignments[:, group] = group[np.argsort(rng.random((samples, len(group))), axis=1)]
    null = distance[patient, assignments].mean(axis=1)
    return {'correct_mae': float(correct), 'mean_shuffled_mae': float(null.mean()),
            'gain_over_shuffled': float(null.mean() - correct),
            'p_one_sided': float((1 + np.count_nonzero(null <= correct + 1e-12)) / (samples + 1)),
            'exchangeable_patients': sum(map(len, exchangeable)), 'permutations': samples}


def replay(study, archive):
    seal = json.loads((study / 'forecast_seal.json').read_text())
    if sha256(archive) != '52bc7a58e39cbe8b973a82868057431f4b645c325d4994d20f11531a875c9d46':
        raise ValueError('Unexpected public Sanger release')
    output = {'utc': datetime.now(timezone.utc).isoformat(), 'source_sha256': sha256(archive), 'panels': {}}
    member = 'EssentialityMatrices/01_corrected_logFCs.tsv'
    with ZipFile(archive) as source, source.open(member) as stream:
        matrix = pd.read_csv(stream, sep='\t', usecols=['Gene', *seal['ids']], index_col='Gene')
    return audit_matrix(study, matrix, seal, output)


def audit_matrix(study, matrix, seal, output):
    if set(matrix.columns) != set(seal['ids']) or not matrix.index.is_unique:
        raise ValueError('The physical source must have one row per gene and all frozen donor columns')
    for panel in seal['panels']:
        forecast = study / f'forecast_{panel}.npz'
        if sha256(forecast) != seal['files'][forecast.name]:
            raise ValueError('Frozen forecast changed')
        score = json.loads((study / f'scores_{panel}.json').read_text())
        with np.load(forecast) as bank:
            observed = matrix.loc[list(bank['genes']), list(bank['ids'])].T
            methods = bank['methods'].tolist()
            predictions = bank['values']
        observed_rank = observed.rank(axis=1)
        mae = audit_table(observed.to_numpy(), predictions)
        expected = np.array([score['methods'][name]['donor_mae'] for name in methods])
        np.testing.assert_allclose(mae, expected, rtol=0, atol=1e-10)
        ranks = []
        for name, predicted in zip(methods, predictions):
            estimates = pd.DataFrame(predicted, index=observed.index, columns=observed.columns).where(observed.notna())
            rank = estimates.rank(axis=1).corrwith(observed_rank, axis=1).fillna(0.).mean()
            ranks.append(abs(rank - score['methods'][name]['mean_rank']))
        if max(ranks) > 1e-10:
            raise ValueError('Rank correlations differ')
        contrasts = {}
        for proposed, reported in score['comparisons'].items():
            row = methods.index(proposed)
            alternatives = [(name, errors.mean()) for i, (name, errors) in enumerate(zip(methods, mae)) if i != row]
            best, best_error = min(alternatives, key=lambda item: item[1])
            delta = best_error - mae[row].mean()
            if best != reported['strongest'] or abs(delta - reported['gain']) > 1e-10:
                raise ValueError('The selected strongest alternative or paired gain differed')
            contrasts[proposed] = {'strongest': best, 'gain': float(delta)}
        alignment = {name: patient_alignment(observed.to_numpy(), predictions[methods.index(name)], np.array(score['tissues']))
                     for name in ('joint_quartiles', 'local_quartiles') if name in methods}
        output['panels'][panel] = {'genes': len(observed.columns), 'patients': len(observed), 'methods': len(methods),
                                   'checked_patient_maes': int(mae.size), 'max_absolute_mae_error': float(abs(mae - expected).max()),
                                   'checked_mean_ranks': len(ranks), 'max_absolute_rank_error': float(max(ranks)),
                                   'contrasts': contrasts, 'within_tissue_patient_alignment': alignment}
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    payload = replay(args.study, args.archive)
    (args.study / 'independent_replay.json').write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
