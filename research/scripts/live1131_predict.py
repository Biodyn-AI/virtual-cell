"""Predict subsequent tracked geometry from exactly four past half-hour images."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import tifffile

from scripts import live1131 as live
from scripts import live1131_fit as fit


def prepare(stack, diameter):
    if stack.ndim != 3 or len(stack) != 4 or diameter not in (30, 60):
        raise ValueError('Expected four grayscale images and diameter 30 or 60 pixels')
    stride = diameter//30
    frames = [live.segment(im[::stride, ::stride], 30) for im in stack]
    # The empty sentinel exposes the last decision without a real future observation.
    rows = live.examples(frames + [frames[-1][:0]])
    xy = frames[-1][rows['index'], :2]*diameter
    return {k: rows[k] for k in ('index', 'x', 'direction')}, xy


def predict(stack, diameter, root, source):
    rows, xy = prepare(stack, diameter)
    src = fit.load(root, source)
    out = {}
    for task in fit.TASKS:
        x, y = fit.training(src, src['clock'] >= 3, task)
        query = fit.design(rows['x'], rows['direction'], task)
        out[task] = fit.learn(x, y, query, fit.weights(len(y)), task)['model']
    return np.column_stack([rows['index'], xy, out['link'], out['area'],
                            out['motion'].reshape(-1, 2)*diameter])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', type=Path, help='four-frame fluorescence TIFF in chronological order')
    parser.add_argument('reference', type=Path, help='1131 live directory with archived feature files')
    parser.add_argument('--source', choices=fit.SITES, required=True)
    parser.add_argument('--diameter', type=int, choices=[30, 60], required=True)
    args = parser.parse_args()
    values = predict(tifffile.imread(args.images), args.diameter, args.reference, args.source)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['detection', 'row_px', 'column_px', 'p_link', 'delta_log_area', 'delta_row_px', 'delta_column_px'])
    writer.writerows(values)
