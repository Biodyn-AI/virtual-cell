"""Predict normalized downstream RNA contrasts using the frozen neural-transfer model."""
import argparse
from pathlib import Path
import json
import numpy as np
from neural_transfer_v2 import paired_forecasts
from neural_transfer_v2_h9 import pilot_law
from neural_transfer_v2_modes import predict as mode_predict
from ucla_npc_score import digest


def locate(source, query):
    lookup={v:i for i,v in enumerate(source)}
    if len(lookup)!=len(source) or len(set(query))!=len(query) or not query or set(query)-lookup.keys():
        raise ValueError('Requested unique labels must be available on the stored axis')
    return [lookup[v] for v in query]


def forecast(bank, targets, genes, pilot, mode_parameters=None):
    gi=locate(bank['genes'],genes)
    multisource='pilot_parameters' in bank
    if mode_parameters is not None and (pilot is None or not multisource):
        raise ValueError('A shared-mode forecast requires the historical bank and two pilot profiles')
    if pilot is None:
        ti=locate(bank['targets'],targets)
        method='historical_multistudy' if multisource else 'regulated_transfer'
        values=bank['predictions'][bank['methods'].tolist().index(method)][np.ix_(ti,gi)]
    else:
        if len(set(pilot['groups']))!=2 or len(pilot['groups'])!=2:
            raise ValueError('Supply two distinct pilot groups')
        ti=locate(pilot['targets'],targets)
        # The empirical prior borrows reliability across targets and bins. Align
        # the entire submitted pilot before subsetting the requested outputs.
        pg=pilot['genes'].tolist()
        weights=bank['variability'][locate(bank['genes'],pg)]
        q=pilot['observed']
        if q.shape!=(2,len(pilot['targets']),len(pg)) or not np.isfinite(q).all():
            raise ValueError('Invalid pilot contrast dimensions or values')
        if mode_parameters is not None:
            method='cross_gene_modes'
            if not np.array_equal(mode_parameters['historical_pilot'],bank['pilot_parameters']):
                raise ValueError('Pilot bank and shared-mode calibrations differ')
            full=mode_predict(q,pg,weights,mode_parameters)
        elif multisource:
            method='historical_pilot'
            full=pilot_law(q,weights,bank['pilot_parameters'])
        else:
            method='pilot_target_bin'
            full=paired_forecasts(q,weights)[method]
        values=full[np.ix_(ti,locate(pg,genes))]
    return dict(targets=np.array(targets),genes=np.array(genes),method=np.array(method),predictions=values)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bank',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--targets',nargs='+',required=True)
    p.add_argument('--pilot',type=Path)
    p.add_argument('--mode-parameters',type=Path,help='Source-fitted cross-gene parameter JSON for two pilot groups')
    args=p.parse_args()
    parameters=json.loads(args.mode_parameters.read_text()) if args.mode_parameters else None
    if parameters is not None and digest(args.bank)!=parameters['inputs']['h9-forecasts.npz']:
        raise ValueError('Expected the registered historical neural bank')
    with np.load(args.bank) as bank:
        if args.pilot:
            with np.load(args.pilot) as pilot:
                future=forecast(bank,args.targets,pilot['genes'].tolist(),pilot,parameters)
        else:
            future=forecast(bank,args.targets,bank['genes'].tolist(),None,parameters)
    np.savez_compressed(args.output,**future)
