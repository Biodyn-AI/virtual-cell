"""Predict human cancer-cell knockout depletion from the 190 measured Project Score landmarks."""
import argparse
import csv
from pathlib import Path

import numpy as np


def read_landmarks(stream, required):
    reader = csv.reader(stream, delimiter='\t')
    header = next(reader, [])
    if not header or header[0] != 'sample_id' or len(set(header)) != len(header):
        raise ValueError('Provide a first column named sample_id and one column per unique gene symbol')
    missing = set(required) - set(header[1:])
    if missing:
        raise ValueError('Missing required measured landmark symbols: ' + ', '.join(sorted(missing)))
    columns = [header.index(g) for g in required]
    ids, values = [], []
    for row in reader:
        if len(row) != len(header) or not row[0] or row[0] in ids:
            raise ValueError('Each patient needs a unique nonempty ID and a complete row of measurements')
        ids.append(row[0]); values.append([float(row[i]) for i in columns])
    x = np.asarray(values, dtype=float)
    if not ids or not np.isfinite(x).all():
        raise ValueError('Each patient needs the 190 finite corrected log-fold changes evaluated by this model')
    return ids, x


def predict(model, query):
    # The export includes the exact numerical kernels on which the original fixed bank was built.
    try:
        from sanger_kernels import component_forecasts
    except ModuleNotFoundError:
        from pancrispr_landmark import component_forecasts
    unused_features = np.zeros((len(model['genes']), 1), dtype=int)
    scores = []
    for start in range(0, len(query), 128):
        # The frozen input bank stored landmark columns contiguously. Reuse its numerical reduction order.
        block = np.asfortranarray(query[start:start+128])
        bank = component_forecasts(model['historical_x'], model['historical_y'], block, unused_features)
        component_values = np.stack([bank[name] for name in model['components']])
        scores.append(np.einsum('gm,mig->ig',model['weights'][model['bins']],component_values).astype('f4'))
    return np.concatenate(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('landmarks', type=Path, help='TSV with sample_id and 190 named Sanger landmark columns')
    parser.add_argument('output', type=Path, help='TSV with gene_symbol and one prediction column per sample')
    parser.add_argument('--parameters', type=Path, default=Path(__file__).with_name('parameters.npz'))
    args = parser.parse_args()
    with np.load(args.parameters) as archive, args.landmarks.open() as stream:
        model = {k:archive[k] for k in archive.files}; ids, query = read_landmarks(stream,model['pilot'])
    predictions = predict(model,query)
    with args.output.open('w',newline='') as stream:
        writer = csv.writer(stream,delimiter='\t',lineterminator='\n'); writer.writerow(['gene_symbol',*ids])
        for gene, row in zip(model['genes'],predictions.T):
            writer.writerow([gene,*[format(float(v),'.9g') for v in row]])


if __name__ == '__main__':main()
