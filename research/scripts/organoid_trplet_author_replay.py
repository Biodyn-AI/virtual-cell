"""Run the deposited TrPLet scripts verbatim on one target per estimator for an independent numerical check."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
import types

import numpy as np
import pandas as pd

from organoid_trplet import digest,fit_one
from organoid_trplet_score import aligned, forecast_file
from sklearn.preprocessing import StandardScaler


class Inputs(list):
    """Minimal equivalent of the Snakemake object used by the two deposited scripts."""


def original(source, assay, prepared, output, query=None, checkpoint=None):
    output.mkdir(exist_ok=True,parents=True)
    with np.load(prepared) as d:
        cols=d['target'];types_=d['estimator'];mini=(d['group']=='Test_gene') & d['supported']
        scaler=StandardScaler().fit(d['x'])
        a=scaler.transform(d['x']);q=scaler.transform(d['q'])
        y=d['y'];query_ids=d['query_ids'][:2]
        families=np.array([s.partition('_')[2].split('_')[0] for s in types_])
        ix=[int(np.flatnonzero(mini&(families==t))[0]) for t in sorted(set(families[mini]))]
        exp={g:fit_one(a,y[:,i],q[:2],types_[i]) for i,g in zip(ix,cols[ix])}
    with np.load(query or assay/'queries.npz') as data:
        if not np.array_equal(query_ids,data['ids'][:2]):raise ValueError('Replay query axis changed')
        # The author's merge uses training cell IDs as columns; neutral query names avoid
        # a pandas suffix collision when re-evaluating previously screened cells.
        query_columns=['query_'+str(i) for i in range(len(query_ids))]
        values=data['tpm'][:2].T if query is not None else np.exp2(data['expr'][:2].astype(float).T)-1
        raw=pd.DataFrame(values,columns=query_columns)
        raw.insert(0,'gene_id',['RNA_'+s for s in data['genes']])
    raw.to_csv(output/'two_samples.tsv',index=False,sep='\t')
    table=pd.read_csv(source/'summary_sheet_bestmodel_bestMpermodel_noKNN.csv')
    table.loc[table.Gene_Name.isin(cols[ix])].to_csv(output/'five_models.csv',index=False)
    score_path=source/'CRISPR_DepMap_23Q2_Score_Chronos.csv'
    exp_path=source/'Expression_23Q2.csv'
    step2=Inputs([str(exp_path),str(output/'two_samples.tsv')]);step2.Chronos=str(score_path)
    step3=Inputs([str(output/'scaled.tsv.gz'),str(exp_path),str(score_path),str(output/'five_models.csv')])
    original_dir=Path.cwd();original_stderr=sys.stderr
    try:
        # The writers also make an empty results/step2 directory under their current directory.
        os.chdir(output)
        for script,inputs,out in [('cellline_step2_zscore.py',step2,'scaled.tsv.gz'),('cellline_step3_dep_predict.py',step3,'verbatim_predictions.csv')]:
            workflow=types.SimpleNamespace(input=inputs,output=[str(output/out)],log=[str(output/(script+'.log'))])
            runpy.run_path(str(source/script),init_globals={'snakemake':workflow})
    finally:
        if sys.stderr is not original_stderr:
            sys.stderr.close()
            sys.stderr=original_stderr
        os.chdir(original_dir)
    observed=pd.read_csv(output/'verbatim_predictions.csv').set_index('Gene')
    delta={g:float(np.max(np.abs(v-observed.loc[g,query_columns].to_numpy(float)))) for g,v in exp.items()}
    checkpoint=checkpoint or prepared.parent
    cg, _, ci, cp = forecast_file(checkpoint, 'panel')
    locked = aligned(cp, ci, cg, query_ids, cols[ix])
    recorded = observed.loc[cols[ix], query_columns].to_numpy(float).T
    checkpoint_delta = np.abs(locked - recorded).max(axis=0)
    report=dict(genes=cols[ix].tolist(),models=types_[ix].tolist(),samples=query_ids.tolist(),max_abs_delta=delta,
                checkpoint_max_abs_delta=dict(zip(cols[ix], checkpoint_delta.tolist())),
                checkpoint_sha256=digest(checkpoint/'panel_predictions.npz'),
                author_scripts={p:digest(source/p) for p in ['cellline_step2_zscore.py','cellline_step3_dep_predict.py']})
    (output/'replay.json').write_text(json.dumps(report,indent=2)+'\n')
    if max(max(delta.values()), checkpoint_delta.max())>1e-4:
        raise ValueError('Numerical mismatch in verbatim workflow replay: '+str(report))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ['source','assay','prepared','output']:ap.add_argument(n,type=Path)
    ap.add_argument('--query',type=Path);ap.add_argument('--checkpoint',type=Path)
    args=ap.parse_args()
    original(*(getattr(args,n).resolve() for n in ['source','assay','prepared','output']),
             query=args.query.resolve() if args.query else None,checkpoint=args.checkpoint.resolve() if args.checkpoint else None)
