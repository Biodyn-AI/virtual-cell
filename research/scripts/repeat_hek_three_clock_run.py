"""Compute HEK293T RNA predictions from a checked, outcome-free input archive."""
import io
import json
import sys

import numpy as np

from repeat_hek_replicate_slopes import resampled_moments
from repeat_hek_three_clock_transfer import three_clock_forecasts


def compute(archive):
    results = {k: archive[k] for k in ('genes', 'minimum', 'chrom', 'fold')}
    rates, support = archive['external_rate'], archive['source_count']
    descriptions = {}
    for site in ('Munich', 'SanDiego'):
        # Native count columns are covered bases and converted bases. The
        # previously validated likelihood accepts converted bases first.
        native = archive[site]
        fields, fits = three_clock_forecasts(native.sum(axis=2)[..., ::-1],
                                              rates, support, archive['fold'])
        names = sorted(fields)
        results[site] = np.column_stack([fields[n] for n in names])
        results['names'] = np.array(names)
        complete = (native[..., 0] > 0).all(axis=(1, 2))
        logs = np.log((native[..., 1]+.5)/(native[..., 0]+1))
        panels = {}
        for threshold in (20, 100, 500):
            for label, eligible in [('all', complete), ('both_sources', complete & (support == 2))]:
                take = eligible & (archive['minimum'] >= threshold)
                metrics = {}
                for adjustment, covariate in [('unadjusted', None), ('rate_adjusted', rates[take])]:
                    metrics[adjustment] = resampled_moments(
                        logs[take], archive['chrom'][take], adjust_for=covariate)
                panels[f'{threshold}/{label}'] = dict(genes=int(take.sum()), metrics=metrics)
        descriptions[site] = dict(fits=fits, panels=panels)
    results['summary'] = np.array(json.dumps(descriptions, allow_nan=False))
    return results


if __name__ == '__main__':
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as archive:
        output = compute(archive)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **output)
    sys.stdout.buffer.write(buffer.getvalue())
