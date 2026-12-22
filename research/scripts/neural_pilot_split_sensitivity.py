"""Reapply frozen neural forecasters across all six ways to choose two pilot groups."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from neural_held_repeat import assess
from neural_pilot_precision import reliability_by_gene,transform
from neural_transfer_v2 import paired_forecasts
from neural_transfer_v2_h9 import column_index,pilot_law
from neural_transfer_v2_modes import predict


def examine(folder,source_bank,modes_path,reliability_path):
    with np.load(folder/'late.npz') as late,np.load(folder/'early.npz') as early:
        if not all(np.array_equal(early[k],late[k]) for k in ('genes','targets')):
            raise ValueError('Group axes differ')
        profiles=np.concatenate((early['profiles'],late['profiles']))
        genes=early['genes'].tolist()
    with np.load(source_bank) as bank:
        var=bank['variability'][column_index(bank['genes'],genes)]
        historical=bank['pilot_parameters']
    modes=json.loads(modes_path.read_text())
    rel=json.loads(reliability_path.read_text())['parameters']
    result={}
    for pair in combinations(range(4),2):
        test=[i for i in range(4) if i not in pair]
        pilots=profiles[list(pair)]
        held=profiles[test]
        predictions={'unchanged':np.zeros_like(pilots[0]),**paired_forecasts(pilots,var)}
        predictions['historical_pilot']=pilot_law(pilots,var,historical)
        base=predict(pilots,genes,var,modes);predictions['cross_gene_modes']=base
        w=reliability_by_gene(pilots,genes,rel['neighborhood'])
        predictions['source_calibrated_reliability']=transform(base,w,rel['floor'],rel['scale'])
        stats={}
        for name,value in predictions.items():
            detail=assess(held,np.broadcast_to(value,held.shape))
            stats[name]={k:float(v.mean()) for k,v in detail.items()}
        repeat=assess(held,held[::-1])
        stats['opposite_held_group']={k:float(v.mean()) for k,v in repeat.items()}
        result[','.join(str(i+1) for i in pair)]=stats
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('folder','source_bank','modes_path','reliability_path','output'):parser.add_argument(key,type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(examine(args.folder,args.source_bank,args.modes_path,args.reliability_path),indent=2,allow_nan=False)+'\n')
