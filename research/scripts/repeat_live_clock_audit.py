"""Decompose division risk errors within each recording for both time periods."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np


def terms(probabilities, outcomes):
    """Exact Brier identity inside one field, including fields with no recorded split."""
    mean = probabilities.mean(axis=0)
    centered = probabilities - mean
    incidence = outcomes.mean()
    association = (centered * (outcomes-incidence)[:,None]).mean(axis=0)
    return ((mean-incidence)**2, (centered**2).mean(axis=0), -2*association,
            np.full(len(mean),incidence*(1-incidence)))


def partition(root):
    scores = json.loads((root/'scores.json').read_text())
    report = {}
    for site, metrics in scores.items():
        with np.load(root/site/'frozen.npz') as predictions, np.load(root/site/'later.npz') as observations:
            for column in ('field','key'):
                np.testing.assert_array_equal(predictions[column], observations[column])
            field, outcomes = predictions['field'], observations['lag'] > 0
            values, names = predictions['prob'], predictions['names'].tolist()
        unique = np.unique(field)
        table = np.mean([terms(values[field==i],outcomes[field==i]) for i in unique],axis=0)
        expected = [metrics['primary']['brier'][n] for n in names]
        np.testing.assert_allclose(table.sum(axis=0), expected, atol=1e-14)
        keys = ['field_rate_bias_squared','prediction_variance','negative_double_covariance','outcome_variance']
        report[site] = {n:dict(zip(keys,v)) for n,v in zip(names,table.T)}
    return report


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('prior',type=Path)
    cli.add_argument('followup',type=Path)
    args = cli.parse_args()
    audit = {period.name:partition(period) for period in (args.prior,args.followup)}
    (args.followup/'decomposition.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
