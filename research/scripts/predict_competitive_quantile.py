"""Read a quantitative H1 mean-expression forecast from a frozen donor prediction."""

import argparse
import json
from pathlib import Path

import numpy as np

from competitive_median import directions
from competitive_quantile import render


def forecast(fitted, tail_model, effect, targets):
    genes = fitted['genes'].tolist()
    if genes != tail_model['genes'].tolist():
        raise ValueError('The fitted models use different gene axes')
    if len(targets) != len(effect) or effect.shape[1] != len(genes):
        raise ValueError('The donor signature shape differs from the target or gene axis')
    return render(fitted, directions(effect, tail_model), [genes.index(t) for t in targets])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model', type=Path, required=True)
    cli.add_argument('--tail-model', type=Path, required=True)
    cli.add_argument('--donor-forecast', type=Path, required=True)
    cli.add_argument('--target', required=True)
    cli.add_argument('--gene', action='append', required=True)
    args = cli.parse_args()
    with (
        np.load(args.model) as fitted,
        np.load(args.tail_model) as tail,
        np.load(args.donor_forecast) as supplied,
    ):
        genes = fitted['genes'].tolist()
        if supplied['genes'].tolist() != genes or supplied['targets'].tolist().count(args.target) != 1:
            cli.error('The supplied donor forecast must contain this target on the fitted H1 gene panel')
        row = supplied['targets'].tolist().index(args.target)
        try:
            values = forecast(fitted, tail, supplied['delta'][[row]], [args.target])[0]
            output = {name: float(values[genes.index(name)]) for name in args.gene}
        except ValueError as exc:
            cli.error(str(exc))
        print(
            json.dumps(
                dict(
                    target=args.target,
                    mean_log_expression=output,
                    cell_line='H1',
                    method=str(fitted['selected']),
                )
            )
        )
