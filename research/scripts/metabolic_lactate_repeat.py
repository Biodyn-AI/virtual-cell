"""Audit the publisher's metabolic table against the authors' independently deposited replicate workbook."""
import argparse
import json
from pathlib import Path
import numpy as np
from openpyxl import load_workbook
from metabolic_lactate_flux import line_name,target,forecasts
from metabolic_lactate_isotope import isotope_fractions
from external_rna_v2 import sha,paired_interval
from metabolic_lactate_delta import alternatives
from metabolic_lactate_isotope import read_mid,complete


def repeat_scores(reps,methods):
    """Average held replicate errors within cells, then give every cell equal weight."""
    errors={k:[] for k in [*methods,'same_line_other_replicates']}
    for cell,cell_reps in enumerate(reps):
        active=cell_reps[np.isfinite(cell_reps).all(1)]
        if len(active)<2:continue
        leave_mean=(active.sum(0)-active)/(len(active)-1)
        guesses={k:v[cell] for k,v in methods.items()}
        guesses['same_line_other_replicates']=leave_mean
        for key,yhat in guesses.items():
            error=abs(active-yhat)
            errors[key].append([error[:,-1].mean(),error.sum(1).mean()/2])
    if not errors['same_line_other_replicates']:raise ValueError('No replicated cell line')
    reference=np.array(errors['same_line_other_replicates'])[:,0]
    return {k:dict(m3_mae=float(np.mean(v,axis=0)[0]),total_variation=float(np.mean(v,axis=0)[1]),cells=len(v),
             gain_vs_other_repeats_95=paired_interval(reference-np.array(v)[:,0])) for k,v in errors.items()}



def matched_malate_repeats(folder,book,tracer,labels,replicates):
    # The published predictors see a mean 24 h malate signal from every parallel culture.
    # Exclude the target replicate's malate measurement as well as its lactate.
    key='Mal'+tracer+'24'
    rows=iter(book[key].values);title=next(rows);columns=list(next(rows))
    indices=[i for i in range(title.index('Replicates'),len(columns)) if columns[i]==key+'m0']
    if len(indices)!=3:raise ValueError('Expected three malate replicate measurements')
    mal_by={line_name(r[1]):isotope_fractions([[r[i+j] for j in range(5)] for i in indices])
            for r in rows if isinstance(r[1],str)}
    with np.load(folder/'inputs.npz') as b:names,groups,train=b['targets'],b['patient'],b['pilot']
    wb=folder/'NSCLC_tableS1.xlsx'
    def baseline_features(targets):
        return np.column_stack([read_mid(wb,targets,'Mal'+tracer+'24',5),
                     read_mid(wb,targets,'Mal'+tracer+'6',5),read_mid(wb,targets,'Lac'+tracer+'6',4)])
    xs=baseline_features(names[train]);y=read_mid(wb,names[train],'Lac'+tracer+'24',4)
    ok=complete(xs,y);x,y,g=xs[ok],y[ok],groups[train][ok]
    settings=json.loads((folder/'delta_seal.json').read_text())['arms'][tracer]['settings']
    losses={}
    for patient in np.unique(g):
        val=g==patient
        for n,c,u in alternatives(x[~val],y[~val],x[val]):
            if c==settings[n]:losses[n]=losses.get(n,0.)+np.abs(u[:,3]-y[val,3]).mean()
    winner=min(losses,key=losses.get)
    qt=baseline_features(labels);q=[];truth=[];repeat=[];cells=[]
    for i,cell in enumerate(labels):
        ml=mal_by.get(line_name(cell),np.full((3,5),np.nan))
        for j in range(3):
            yr=replicates[i];valid=np.arange(3)!=j
            if (not np.isfinite(yr[j]).all() or not np.isfinite(yr[valid]).all()
                    or not np.isfinite(ml[valid]).all()):continue
            query=qt[i].copy();query[:5]=ml[valid].mean(0)
            q.append(query);truth.append(yr[j]);repeat.append(yr[valid].mean(0));cells.append(cell)
    truth,repeat,cells=np.array(truth),np.array(repeat),np.array(cells)
    def by_cell(v):return np.array([v[cells==s].mean() for s in np.unique(cells)])
    ref=by_cell(np.abs(repeat[:,3]-truth[:,3]));metrics={}
    for n,c,u in alternatives(x,y,np.array(q)):
        if c!=settings[n]:continue
        loss=by_cell(np.abs(u[:,3]-truth[:,3]));diff=ref-loss
        metrics[n]=dict(mae=float(loss.mean()),gain_vs_repeat=float(diff.mean()),gain_95=paired_interval(diff))
    return dict(cells=len(np.unique(cells)),individual_measurements=len(truth),reference_mae=float(ref.mean()),
                development_selected=winner,methods=metrics)

def audit(folder):
    raw=folder/'NSCLC_author.xlsx'
    book=load_workbook(raw,read_only=True,data_only=True)
    with np.load(folder/'inputs.npz') as d:
        names,q,pilot,x,y=d['targets'],d['q'],d['pilot'],d['x'],d['y']
    e={};rows=iter(book['NOVA'].values);header=next(rows)
    for row in rows:
        if isinstance(row[1],str):e[line_name(row[1])]=row
    aligned=[]
    for i,name in enumerate(names):
        if line_name(name) in e:aligned.append((i,e[line_name(name)]))
    ix=[i for i,row in aligned]
    errors={};mismatch=set()
    truth=target(folder,names)
    for v,k in [(q[:,0],'Glc'),(q[:,1],'Gln'),(q[:,2],'Glu'),(truth,'Lac')]:
        published=np.array([row[header.index(k)] for _,row in aligned],float)
        delta=np.abs(published-v[ix]);errors[k]=float(np.nanmax(delta))
        mismatch.update(names[ix][delta>.001].tolist())
    out=dict(sha=sha(raw),exchange_common_rows=len(ix),exchange_max_abs_difference=errors)
    out['exchange_discordant_above_0.001']=sorted(mismatch)
    # Sensitivity excludes ambiguous names from both local training and evaluation. Other
    # source lines stay as registered; the primary release remains the publisher's table.
    clean=~np.isin(names,sorted(mismatch))
    for local in [False,True]:
        mask=clean & ~pilot if local else clean
        src=clean & pilot
        train_x,train_y=(q[src],truth[src]) if local else (x,y)
        scale=1. if local else np.median(q[mask,0])/np.median(x[:,0])
        pred,_=forecasts(train_x,train_y,q[mask],scale)
        out['clean_pilot' if local else 'clean_external']=dict(rows=int(mask.sum()),
             mae={k:float(np.mean(np.abs(v-truth[mask]))) for k,v in pred.items()})
    for tracer in ('G','Q'):
        key='Lac'+tracer+'24'
        rows=iter(book[key].values);title=next(rows);cols=list(next(rows))
        start=title.index('Replicates')
        indices=[i for i in range(start,len(cols)) if cols[i]==key+'m0']
        if not len(indices)==3:raise ValueError('Unexpected replicate column layout')
        by_id={}
        for row in rows:
            if isinstance(row[1],str):
                by_id[line_name(row[1])]=isotope_fractions([[row[i+j] for j in range(4)] for i in indices])
        with np.load(folder/('delta_'+tracer+'.npz')) as bank:
            take=[i for i,n in enumerate(bank['targets']) if line_name(n) in by_id]
            arr=np.array([by_id[line_name(bank['targets'][i])] for i in take])
            ok=np.isfinite(arr).all(2).sum(1)>=2
            idx=np.array(take)[ok]
            arr=arr[ok];labels=bank['targets'][idx]
            preds={n:bank[n][idx] for n in bank.files if n not in ('patients','targets')}
            y=read_mid(folder/'NSCLC_tableS1.xlsx',labels,key,4)
            match=np.isfinite(y).all(1)
            mean=np.nanmean(arr,axis=1)
            diff=abs(y[match]-mean[match])
            out[tracer]=dict(common_held_lines=labels[match].tolist(),matching_individual_replicates=int(np.isfinite(arr[match]).all(2).sum()),
                    max_mean_difference=float(diff.max()),median_mean_difference=float(np.median(diff)),
                    methods=repeat_scores(arr[match],{n:v[match] for n,v in preds.items()}),
                    leave_matched_malate_out=matched_malate_repeats(folder,book,tracer,labels[match],arr[match]))
    book.close()
    (folder/'repeat_scores.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);a=p.parse_args()
    audit(a.folder)
