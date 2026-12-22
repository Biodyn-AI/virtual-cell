"""Reproduce the portable 64-gene predictor and separate assay-wide from specific variation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from organoid_batch_transfer import CULTURES, IDS, REFERENCES
from organoid_fitness_assay_score import differences
from predict_organoid_pilot_severity import make_fit, predict, remove_global_shift_and_scale


def diagnose(inputs,assay,folder):
    seal=json.loads((folder/'seal.json').read_text())
    table=pd.read_csv(assay).set_index('gene',verify_integrity=True)
    first_cols=[n+'.batch1.plasmid' for n in CULTURES]
    cal_cols=[CULTURES[0]+'.batch2.'+r for r in REFERENCES]
    with np.load(inputs) as d:
        training=~d['held'] & ~np.isin(d['patient'],seal['patients'])
        observed=np.isin(d['genes'],table.dropna(subset=[first_cols[0],*cal_cols]).index)
        center=np.median(d['y'][training[~d['held']]][:,observed],axis=0)
        genes=d['genes'][observed]
    panel=np.array([genes.tolist().index(n) for n in seal['pilot_genes']])
    remaining=~np.isin(genes,genes[panel])
    first=table.loc[genes,first_cols].to_numpy().T
    # Deliberately reverse input axis to check that the portable mapping uses names.
    query_genes=genes[panel][::-1]
    incoming=first[1:,panel][:,::-1]
    np.savez_compressed(folder/'example_64gene_query.npz',genes=query_genes,fitness=incoming,ids=IDS[1:])
    report={}
    for ref,cal_col in zip(REFERENCES,cal_cols):
        target=table.loc[genes,cal_col].to_numpy()
        fit=make_fit(center,genes,panel,first[0],target)
        np.savez_compressed(folder/f'portable_{ref}.npz',**fit)
        estimated=predict(fit,query_genes,incoming)[:,remaining]
        with np.load(folder/f'{ref}_full.npz') as d:
            if not np.array_equal(d['genes'],genes[remaining]):
                raise ValueError('Frozen gene order differs')
            bank=dict(zip(d['methods'],d['predictions']))
        replay_max=float(np.max(abs(estimated-bank['affine_pilot_severity'])))
        if replay_max>1e-5:
            raise ValueError('Portable fit did not reproduce frozen predictions')
        truth=table.loc[genes[remaining],[c+'.batch2.'+ref for c in CULTURES[1:]]].to_numpy().T
        axis=center[remaining].astype(float)
        stripped=remove_global_shift_and_scale(truth,axis)
        delta=truth[1]-truth[0]
        specific_delta=stripped[1]-stripped[0]
        detail={}
        for name,value in bank.items():
            specific=remove_global_shift_and_scale(value.astype(float),axis)
            # Float32 rounding of an exactly affine forecast is below assay resolution.
            if np.linalg.norm(specific[1]-specific[0])<1e-5*np.linalg.norm(delta):
                specific=np.broadcast_to(specific.mean(0),specific.shape)
            detail[name]=differences(stripped,specific)
        report[ref]=dict(maximum_replay_error=replay_max,
            fraction_between_culture_variance_explained_by_global_scale=float(1-np.var(specific_delta)/np.var(delta)),
            methods_after_removing_global_level_and_scale=detail)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('inputs','assay','folder'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    (args.folder/'diagnostics.json').write_text(json.dumps(diagnose(args.inputs,args.assay,args.folder),indent=2,allow_nan=False)+'\n')
