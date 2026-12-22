"""Certify new TrPLet gene forecasts against two historical reference samples."""
import argparse
import json
from pathlib import Path
import numpy as np
from organoid_trplet import digest
from organoid_trplet_score import axis_map


def certified_columns(reference, replay, tolerance=2e-6):
    if reference.shape != replay.shape or reference.ndim != 2 or reference.shape[0] != 2:
        raise ValueError('Two historically measured numerical reference predictions are required per target')
    errors=np.max(np.abs(reference-replay),axis=0)
    return np.isfinite(errors)&(errors<=tolerance),errors


def certify(historical, folder):
    native=folder/'canonical';query=json.loads((folder/'query_seal.json').read_text());m=len(query['query_ids'])
    source=historical/'all_predictions.npz';new=native/'all_predictions.npz';target=native/'new_organoid_predictions.npz'
    for path in [source,new]:
        if digest(path)!=json.loads((path.parent/'all_seal.json').read_text())['sha256']:raise ValueError('Historical or new full-bank checksum changed')
    if target.exists():raise ValueError('Numerical receiving prediction already sealed')
    with np.load(source) as old,np.load(new) as candidate:
        np.testing.assert_array_equal(candidate['genes'],old['genes'])
        np.testing.assert_array_equal(candidate['ids'],query['query_ids']+query['control_ids'])
        rows=axis_map(old['ids'],query['control_ids']);eligible,errors=certified_columns(old['p'][rows],candidate['p'][m:])
        excluded={g:float(v) for g,v in zip(candidate['genes'][~eligible],errors[~eligible])}
        if eligible.mean()<.99:raise ValueError('More than one percent of source targets fail historical replay')
        np.savez_compressed(target,genes=candidate['genes'][eligible],ids=candidate['ids'][:m],p=candidate['p'][:m,eligible],estimator=candidate['estimator'][eligible],group=candidate['group'][eligible])
    receipt=dict(file=target.name,forecast_sha256=digest(target),query_sha256=query['query_sha256'],source_sha256=query['source_sha256'],original_forecast_sha256=digest(source),
                 all_new_forecasts_sha256=digest(new),source_targets=len(eligible),genes=int(eligible.sum()),samples=m,control_ids=query['control_ids'],
                 replay_tolerance=2e-6,historical_replay_max_error=float(np.max(errors[eligible])),excluded_control_errors=excluded)
    (native/'new_organoid_seal.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('historical',type=Path);parser.add_argument('folder',type=Path)
    args=parser.parse_args();certify(args.historical,args.folder)
