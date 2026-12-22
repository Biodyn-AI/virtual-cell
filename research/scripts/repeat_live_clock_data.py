"""Advance both fixed live-cell time series to 92 h while reproducing the earlier 72 h."""
import argparse
import json
from pathlib import Path
import numpy as np
from scripts.repeat_live_division import feature_names, extra_history
from scripts.repeat_live_division_data import clemson, granada, sha


def save(root, prior, name, panels):
    folder = root/name
    folder.mkdir(exist_ok=True)
    records = []
    for field, rows in panels:
        x = np.asarray([row['x'] for row in rows], dtype=np.float32)
        assert np.isfinite(x).all() and x.shape == (len(rows), len(feature_names)+len(extra_history))
        records.append((x, np.full(len(rows), field, dtype=np.int16),
                        np.array([row['key'] for row in rows]),
                        np.array([row['status'] for row in rows],dtype=np.int8)))
    x, field, key, lag = (np.concatenate(blocks) for blocks in zip(*records))
    early = x[:,0] <= 46
    previous = (x[:,0] >= 48) & (x[:,0] <= 70)
    for mask, label in ((early,'pilot'), (previous,'query')):
        with np.load(prior/name/(label+'.npz')) as original:
            np.testing.assert_array_equal(original['x'], x[mask,:len(feature_names)])
            np.testing.assert_array_equal(original['field'], field[mask])
            np.testing.assert_array_equal(original['key'], key[mask])
        source = 'pilot' if label=='pilot' else 'later'
        with np.load(prior/name/(source+'.npz')) as original:
            np.testing.assert_array_equal(original['lag'], lag[mask])
    train, test = early | previous, x[:,0] >= 72
    assert np.unique(x[test,0]).tolist() == list(range(72,92,2))
    assert np.array_equal(np.unique(field[test]),np.unique(field[train]))
    np.savez_compressed(folder/'pilot.npz', x=x[train],field=field[train],key=key[train],lag=lag[train])
    np.savez_compressed(folder/'query.npz', x=x[test],field=field[test],key=key[test])
    np.savez_compressed(folder/'later.npz', field=field[test],key=key[test],lag=lag[test])
    print(name, 'prior verified', early.sum(), previous.sum(), 'pilot', train.sum(), 'queries', test.sum(), flush=True)
    return {f:sha(folder/f) for f in ('pilot.npz','query.npz','later.npz')}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('prior', type=Path)
    cli.add_argument('root', type=Path)
    cli.add_argument('site', choices=['granada','clemson'])
    args = cli.parse_args()
    prior, base = args.prior, args.root
    receipts = {}
    if args.site == 'clemson':
        for name, ids in [('Clemson20',[1, 2, 3, 4, 5, 6]), ('Clemson10',[10, 11, 12, 13, 15, 18, 19])]:
            panels = ((i,clemson(prior/'raw'/f'mdamb_FLD_{i}.xml',hours=92,expanded=True)) for i in ids)
            receipts[name] = save(base,prior,name,panels)
    else:
        panels = granada(prior/'raw'/'transient.json',hours=92,expanded=True)
        receipts['Granada'] = save(base,prior,'Granada',panels)
    receipts['source_recovery'] = sha(prior/'data_recovery.json')
    (base/(args.site+'_panels.json')).write_text(json.dumps(receipts,indent=2)+'\n')
