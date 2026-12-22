"""Compare only pairs for which the MSK authors reported both numerical beta values."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from organoid_msk_prostate import STUDY
from organoid_msk_prostate_score import registered_donor
from organoid_trplet_score import axis_map


def matched_pairs(rows, genes, ids):
    source=rows[rows.gene.isin(genes)&rows.PDO.isin(ids)].copy()
    pairs=[]
    for gene,group in source.groupby('gene'):
        for (left,bl),(right,br) in itertools.combinations(group[['PDO','beta']].itertuples(index=False,name=None),2):
            if bl!=br:
                pairs.append((list(ids).index(left),list(ids).index(right),list(genes).index(gene),np.sign(br-bl)))
    return source,pairs


def evaluate(root):
    study=root/'analyses'/STUDY
    rows=pd.read_csv(study/'published/table1_exact.csv')
    rows.PDO=rows.PDO.map(registered_donor)
    if rows.duplicated(['PDO','gene']).any():raise ValueError('Duplicate published beta')
    meta=pd.read_csv(study/'donor_metadata.csv').set_index('id')
    with np.load(study/'project_forecasts.npz') as z:
        ids=z['ids'];genes=z['genes']
        methods=dict(zip(z['methods'],z['fitness']))
    extra={}
    with np.load(study/'weke/native-forecasts.npz') as b:
        order=axis_map(b['ids'],ids)
        extra['WEKE_effect']=(b['genes'],b['original_effect'][order])
        extra['WEKE_probability']=(b['genes'],-b['original_p'][order])
    trplet=study/'trplet/canonical/new_organoid_predictions.npz'
    if trplet.exists():
        with np.load(trplet) as b:
            extra['TrPLet']=(b['genes'],b['p'][axis_map(b['ids'],ids)])
    full=genes[np.isin(genes,rows.gene)]
    common=full.copy()
    for axis,values in extra.values():
        common=common[np.isin(common,axis)]
        common=common[np.isfinite(values[:,axis_map(axis,common)]).all(0)]
    result={}
    for cohort,keep in [('all',np.ones(len(ids),bool)),('no_identified_broad_model',~meta.loc[ids,'KnownBroadModel'].to_numpy())]:
        for panel,targets in [('project',full),('all_external',common)]:
            selected,pairs=matched_pairs(rows,targets,ids[keep])
            if not pairs:continue
            bank={k:v[np.ix_(keep,axis_map(genes,targets))] for k,v in methods.items()}
            if panel=='all_external':
                for k,(axis,v) in extra.items():bank[k]=v[np.ix_(keep,axis_map(axis,targets))]
            accuracy={}
            for name,v in bank.items():
                points=[.5*(1+sign*np.sign(v[right,col]-v[left,col])) for left,right,col,sign in pairs]
                accuracy[str(name)]=float(np.mean(points))
            result[cohort+'_'+panel]=dict(genes=int(selected.gene.nunique()),donors=int(selected.PDO.nunique()),
                reported_values=len(selected),same_gene_pairs=len(pairs),accuracy=accuracy)
    (study/'table_scores.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    evaluate(parser.parse_args().root)
