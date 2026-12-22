"""Score the frozen gastric organoid CRISPRi predictions with an independent gene join."""
import argparse
import json
from pathlib import Path
import numpy as np
from openpyxl import load_workbook
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from fresh_organoid_gastric import ASSAYS, STUDY
from organoid_trplet import digest
from organoid_trplet_score import axis_map


def align_screen_blocks(consensus, replicates):
    genes=[g for g,v,h in consensus if isinstance(g,str) and not g.startswith('pseudo_')]
    admitted=set(genes)
    actual={g:(v,h) for g,v,h in consensus if g in admitted}
    side={g:(a,b,c) for g,a,b,c in replicates if g in actual}
    if len(genes)!=len(set(genes)) or len(side)!=len(actual) or len([r for r in replicates if r[0] in actual])!=len(side):
        raise ValueError('The two independently positioned source tables need a one-to-one gene join')
    values=np.asarray([[actual[g][0],side[g][0],side[g][1],side[g][2]] for g in genes],dtype=float).T
    if not np.isfinite(values).all() or not np.allclose(values[0],values[3],rtol=0,atol=1e-12):raise ValueError('Two published consensus columns disagree')
    return np.array(genes),values[:3],np.array([bool(actual[g][1]) and actual[g][0]<0 for g in genes])


def rank_metrics(y,prediction,hits,top=100):
    if not np.isfinite(y).all() or not np.isfinite(prediction).all():raise ValueError('Ranking received nonfinite scores')
    t=min(top,len(y));observed=np.argsort(y,kind='stable')[:t]; nominated=np.argsort(prediction,kind='stable')[:t]
    rho=np.corrcoef(rankdata(y),rankdata(prediction))[0,1] if np.ptp(prediction)>0 and np.ptp(y)>0 else None
    auc=roc_auc_score(hits,-prediction) if np.unique(hits).size==2 else None
    return dict(spearman=float(rho) if rho is not None else None,top_overlap=int(np.intersect1d(observed,nominated).size),budget=t,
                defect_auroc=float(auc) if auc is not None else None)


def load_screen(source):
    workbook=load_workbook(source,read_only=True,data_only=True);s=workbook['Sup Data 5'];rows=iter(s.values);labels=next(rows);columns=next(rows)
    if [labels[i] for i in [0,6,12,18]]!=['CRISPRi screen cell growth hits','Rep1','Rep2','ave_Rep1_Rep2'] or any(columns[i]!='average phenotype of strongest 3' for i in (2,8,14,20)):
        raise ValueError('Unrecognized replicate or phenotype table layout')
    main=[];side=[];transcripts={}
    for r in rows:
        main.append((r[0],r[2],r[3]));side.append((r[5],r[8],r[14],r[20]));transcripts[r[5]]=(r[6],r[12],r[18])
    workbook.close()
    genes,values,hits=align_screen_blocks(main,side)
    if len(genes)!=1952 or len(main)!=3904:raise ValueError('Different screen/library size')
    native_diff=np.abs(values[0]-values[1:].mean(0));discordant=native_diff>1e-10
    return genes,values,hits,dict(real_genes=len(genes),synthetic_controls=len(main)-len(genes),called_growth_defect=int(hits.sum()),
        called_any_real=int(sum(bool(flag) for g,_,flag in main if not g.startswith('pseudo_'))),replicate_spearman=rank_metrics(values[1],values[2],hits)['spearman'],
        native_consensus_differs_from_arithmetic_mean=int(discordant.sum()),largest_native_difference=float(native_diff.max()),
        separately_chosen_transcript_among_differences=int(sum(len(set(transcripts[g]))>1 for g in genes[discordant])))


def score(root):
    study=root/'analyses'/STUDY;source=root/'source-archives'/STUDY
    seal=json.loads((study/'global_seal.json').read_text());
    for name,value in seal['files'].items():
        if digest(study/name)!=value:raise ValueError(f'Frozen forecast changed: {name}')
    genes,y,hits,source_info=load_screen(source/ASSAYS[0]);bank={}
    np.savez_compressed(study/'actual.npz',genes=genes,values=y,defect=hits,conditions=['authors_consensus','screen1','screen2'])
    with np.load(study/'empirical.npz') as b:
        ids=b['ids'];bank.update({name:(b['genes'],v) for name,v in zip(b['methods'],b['values'])})
    with np.load(study/'weke/native-forecasts.npz') as b:
        np.testing.assert_array_equal(b['ids'],ids)
        bank['WEKE_effect']=(b['genes'],b['original_effect']);bank['WEKE_essentiality_probability']=(b['genes'],-b['original_p'])
    with np.load(study/'trplet/canonical/new_organoid_predictions.npz') as b:
        np.testing.assert_array_equal(b['ids'],ids);bank['TrPLet']=(b['genes'],b['p'])
    with np.load(study/'nomination_fresh_gastric.npz') as b:
        np.testing.assert_array_equal(b['ids'],ids)
        for k in ('broad_individual','broad_static'):bank['nomination_'+k]=(b['genes'],-b[k])
    panels={}
    for panel in ('all_methods','expanded_without_trplet'):
        methods={k:v for k,v in bank.items() if not (panel=='expanded_without_trplet' and k=='TrPLet')}
        eligible=sorted(set(genes).intersection(*(set(g) for g,_ in methods.values())));j=axis_map(genes,eligible)
        entry=dict(genes=eligible,results={},observed_defects=int(hits[j].sum()))
        for name,(gene_axis,p) in methods.items():
            c=axis_map(gene_axis,eligible);entry['results'][name]={}
            for i,identifier in enumerate(ids):
                entry['results'][name][identifier]={label:rank_metrics(values[j],p[i,c],hits[j]) for values,label in zip(y,('consensus','replicate1','replicate2'))}
        panels[panel]=entry
    report=dict(screen=source_info,source_sha256=digest(source/ASSAYS[0]),global_seal_sha256=digest(study/'global_seal.json'),observations_sha256=digest(study/'actual.npz'),panels=panels)
    (study/'scores.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);args=parser.parse_args();score(args.root)
