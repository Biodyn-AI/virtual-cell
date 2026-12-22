"""Issue a regularized cell-division forecast and all preassigned alternatives."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from scripts.repeat_live_division import feature_names
from scripts.repeat_live_division_predict import predict, combine_risks, boost


def stabilise(prediction, prior, positives):
    """Use fewer extreme probabilities when the training pilot contains few events."""
    weight = positives / (positives + 650)
    return prior + weight * (prediction - prior)


def forecast(x, lag, q, frames_per_hour):
    bank = predict(x, lag, q, frames_per_hour)
    y = lag > 0
    early = y & (lag <= frames_per_hour//2)
    delayed = ~early
    prior = .5 * (y.mean() + y[x[:,0]>=48].mean())
    bank['late_prior'] = np.full(len(q), prior)
    bank['depth6'] = boost(x, y, q, 6)
    bank['depth9'] = boost(x, y, q, 9)
    direct = (bank['depth6'] + bank['deep_boost'] + bank['depth9']) / 3
    imminent = boost(x, early, q, 7)
    later = boost(x[delayed], y[delayed], q, 7)
    conditional = combine_risks(imminent, later)
    mixture = (direct + conditional) / 2
    bank.update(deep_direct=direct, deep_conditional=conditional, unshrunk=mixture,
                stable_direct=stabilise(direct,prior,y.sum()),
                stable_conditional=stabilise(conditional,prior,y.sum()),
                adaptive_phase=stabilise(mixture,prior,y.sum()))
    return bank


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    folder = cli.parse_args().folder
    with np.load(folder/'pilot.npz') as train, np.load(folder/'query.npz') as query:
        assert set(query.files) == {'x','field','key'}
        x, lag = train['x'], train['lag']
        q, key, field = query['x'], query['key'], query['field']
        assert np.max(x[:,0])==70 and np.min(q[:,0])==72
    frames = 2 if folder.name=='Granada' else 4
    rows = np.sort(np.random.default_rng(20261214).choice(len(x),1536,replace=False))
    for file, keep in [('small.npz', rows), ('candidate.npz', slice(None))]:
        predictions = forecast(x[keep],lag[keep],q,frames)
        if file=='candidate.npz':
            # Prior features alone can be competitive when the event count is small.
            old = predict(x[:,:len(feature_names)],lag,q[:,:len(feature_names)],frames)
            predictions.update({'original_'+name:p for name,p in old.items()})
        values = np.column_stack(list(predictions.values()))
        assert np.all((0<=values)&(values<=1))
        with (folder/file).open('xb') as stream:
            np.savez_compressed(stream, field=field,key=key,contexts=rows,names=list(predictions),prob=values)
