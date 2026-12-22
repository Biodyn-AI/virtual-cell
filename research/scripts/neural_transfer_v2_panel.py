"""Add published H1 donor predictors to the complete registered intervention roster."""
import argparse
from pathlib import Path
import numpy as np
from competitive_arc_reference_predict import predict
from competitive_median import directions
from competitive_wtc11_quantile import absolute


def combine(transfer, h1_path, fitted_path, tail_path, output):
    with np.load(transfer) as source:
        targets=source['targets'].tolist(); genes=source['genes'].tolist()
        names=source['methods'].tolist(); values=list(source['predictions'])
        variability=source['variability']
    with np.load(h1_path/'donors.npz') as donors, np.load(h1_path/'forecasts.npz') as h1:
        available=donors['targets'].tolist()
        if h1['targets'].tolist()!=available or donors['genes'].tolist()!=h1['genes'].tolist():
            raise ValueError('Source axes disagree')
        with np.load(tail_path) as direction, np.load(fitted_path) as fitted:
            if fitted['genes'].tolist()!=donors['genes'].tolist():
                raise ValueError('Median forecast on wrong gene axis')
            delta=predict(direction,{'nour':donors['nour']},available)['delta']
            med=absolute(fitted,directions(delta,direction),available)-fitted['control']
        index={g:i for i,g in enumerate(h1['genes'])}
        gj=[index[g] for g in genes]
        ti=[targets.index(t) for t in available]
        for name, predictions in [('h1_joint',h1['joint']),('published_liu',h1['liu']),
                                  ('h1_conditional',med),('raw_kolf',np.nan_to_num(donors['nour']))]:
            full=np.zeros((len(targets),len(genes)))
            full[ti]=predictions[:,gj]
            names.append(name)
            values.append(full)
    np.savez_compressed(output, genes=np.array(genes), targets=np.array(targets), methods=np.array(names),
                        predictions=np.stack(values),variability=variability)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('transfer','h1_path','fitted_path','tail_path','output'):
        p.add_argument(k,type=Path)
    combine(**vars(p.parse_args()))
