"""Report a quantitative H1 forecast under the validated absolute-expression model."""

import argparse
import json
from pathlib import Path

import numpy as np

from competitive_median import predict_median

if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--bank', type=Path, required=True)
    cli.add_argument('--target', required=True)
    cli.add_argument('--gene', action='append', required=True)
    args = cli.parse_args()
    with np.load(args.bank) as model:
        if model['rule'].item() != 'neighbors0_weight0':
            cli.error('This interface requires the validated unconditional H1 fit')
        genes = model['genes'].tolist()
        try:
            forecast = predict_median(model, args.target)
            values = {g: float(forecast[genes.index(g)]) for g in args.gene}
        except ValueError as exc:
            cli.error(str(exc))
        print(
            json.dumps(
                dict(
                    target=args.target,
                    mean_log_expression=values,
                    downstream_rule='H1 training median',
                    direct_retention=float(model['retention']),
                    tested_on='100 retrospective H1 CRISPRi interventions',
                )
            )
        )
