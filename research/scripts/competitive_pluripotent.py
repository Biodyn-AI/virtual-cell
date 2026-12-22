"""Benchmark transfer of signed downstream human RNA responses into previously unseen iPSC screens."""
import argparse
from hashlib import sha256
from pathlib import Path
import warnings

import numpy as np

from competitive_crispri import DEV, dump, load
from competitive_crispri_genome import LABS

BLENDS=(0.,.25,.5,.75,1.)


def reliability_mix(h1,cancer,first,second):
    noise=np.abs(first-second)/2
    weight=np.divide(np.abs(h1),np.abs(h1)+noise,out=np.zeros_like(h1),where=(np.abs(h1)+noise)>0)
    return weight*h1+(1-weight)*cancer


def row_correlations(observed,predicted):
    y=observed-observed.mean(axis=1,keepdims=True)
    p=predicted-predicted.mean(axis=1,keepdims=True)
    denom=np.sqrt((y*y).sum(axis=1)*(p*p).sum(axis=1))
    return np.divide((y*p).sum(axis=1),denom,out=np.zeros_like(denom),where=denom>0)


def identification(observed,predicted):
    # The same gene columns enter every candidate's score. Equal candidates share their average rank.
    def standardized(a):
        b=a-a.mean(axis=1,keepdims=True)
        norm=np.sqrt((b*b).sum(axis=1,keepdims=True))
        return np.divide(b,norm,out=np.zeros_like(b),where=norm>0)
    sim=standardized(observed)@standardized(predicted).T
    correct=sim.diagonal()[:,None]
    tied=np.isclose(sim,correct,rtol=1.e-6,atol=1.e-7)
    ranks=1+((sim>correct)&~tied).sum(axis=1)+(tied.sum(axis=1)-1)/2
    return dict(median_rank=float(np.median(ranks)),mean_reciprocal_rank=float((1/ranks).mean()),
                top1=float((ranks==1).mean()),n=len(ranks),genes=observed.shape[1])


def candidates(bank):
    h1=bank['H1']; refs=bank['lab_mean']
    methods={k:bank[k] for k in ('H1','lab_mean','pooled_mean','H1_reliable',*DEV)}
    methods['H1_common']=np.broadcast_to(bank['H1_common'],h1.shape)
    methods['H1_specific']=h1-bank['H1_common']
    methods['zero']=np.zeros_like(h1)
    for fraction in BLENDS[1:-1]:
        methods[f'H1_{fraction:.2f}_reference']=(fraction*h1+(1.-fraction)*refs)
    return methods


def save_bank(source,axes,bankpath,receipt):
    names=load(axes);targets=names['targets'];genes=names['genes']
    required=['H1_held',*DEV]
    source_sha={}; stocks={}
    for name in required:
        path=source/(name+'.npz');source_sha[name]=sha256(path.read_bytes()).hexdigest()
        with np.load(path) as f:
            stocks[name]={k:f[k] for k in ('effect','count','control','cpm')}
            if name=='H1_held':stocks[name].update(first=f['half_a'],second=f['half_b'])
    h=stocks['H1_held'];size=(len(targets),len(genes))
    if any(v['effect'].shape!=size for v in stocks.values()):raise ValueError('Mismatched donor axes')
    supported=np.stack([stocks[s]['count']>=50 for s in DEV])
    eligibility=(h['count']>=50)&supported.any(axis=0)
    # Preserve a per-target support flag for each source. Single-source forecasts fall back to zero on unsupported targets.
    raw={s:np.where((stocks[s]['count'][:,None]>=50)&(stocks[s]['cpm'][None,:]>=1),stocks[s]['effect'],np.nan) for s in DEV}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        pooled=np.nan_to_num(np.nanmean(list(raw.values()),axis=0))
        by_lab=[np.nanmean([raw[s] for s in group],axis=0) for group in LABS]
        lab=np.nan_to_num(np.nanmean(by_lab,axis=0))
        h1=np.nan_to_num(h['effect'])
        common=np.nanmean(h['effect'][h['count']>=50],axis=0)
    reliability=reliability_mix(h1,lab,np.nan_to_num(h['first']),np.nan_to_num(h['second']))
    bank=dict(H1=h1,H1_common=np.nan_to_num(common),H1_reliable=reliability,lab_mean=lab,pooled_mean=pooled,
              eligible=eligibility,h1_control=h['control'],h1_cpm=h['cpm'],single_coverage=supported,
              genes=np.asarray(genes),targets=np.asarray(targets))
    bank.update({s:np.nan_to_num(a) for s,a in raw.items()})
    np.savez_compressed(bankpath,**bank)
    dump(receipt,dict(axes_sha256=sha256(axes.read_bytes()).hexdigest(),source_sha256=source_sha,
                      arrays={k:sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in bank.items()},
                      eligible_targets=int(eligibility.sum()),sources=list(DEV),methods=list(candidates(bank))))


def assess(held,bank,receipt,additional=None):
    registered=load(receipt)
    for k,v in bank.items():
        if sha256(np.ascontiguousarray(v).tobytes()).hexdigest()!=registered['arrays'][k]:raise ValueError('Source bank changed')
    truth=held['effect']
    if not np.array_equal(held['genes'],bank['genes']) or not np.array_equal(held['targets'],bank['targets']):
        raise ValueError('Receiving assay axes changed')
    mask=(bank['h1_cpm']>=1)&~np.isin(bank['genes'],bank['targets'])
    eligible=bank['eligible']&(np.isfinite(truth[:,mask]).sum(axis=1)>=100)
    ins=np.where(eligible)[0]; names=bank['targets'][ins].tolist()
    if len(ins)<2:raise ValueError('Fewer than two comparable interventions')
    # Require a common feature panel across interventions for valid retrieval and paired uncertainty.
    mask &= np.isfinite(truth[ins]).all(axis=0)
    if mask.sum()<100: raise ValueError('Too few jointly observed genes')
    truth=truth[np.ix_(ins,mask)].astype(np.float64)
    rng=np.random.default_rng(22037)
    shuffler=rng.permutation(len(ins))
    boot=rng.integers(len(ins),size=(2000,len(ins)))
    scores={}; mean_corr={}
    methods=candidates(bank)
    if additional is not None:
        methods={k:methods[k] for k in ('H1','pooled_mean','lab_mean','H1_common','H1_specific')}
        methods.update(additional)
    for method,matrix in methods.items():
        pred=matrix[np.ix_(ins,mask)].astype(np.float64)
        corr=row_correlations(truth,pred)
        centered=row_correlations(truth-truth.mean(axis=0),pred-pred.mean(axis=0))
        signs=(truth!=0)&(pred!=0)
        directional=np.divide(((np.sign(truth)==np.sign(pred))&signs).sum(axis=1),signs.sum(axis=1),
                              out=np.full(len(ins),np.nan),where=signs.sum(axis=1)>0)
        shuffle=row_correlations(truth,pred[shuffler]);mean_corr[method]=corr
        scores[method]=dict(mean_correlation=float(corr.mean()),centered_correlation=float(centered.mean()),
            shuffled=float(shuffle.mean()),direction=float(np.nanmean(directional)) if np.isfinite(directional).any() else None,
            n_direction_pairs=int(signs.sum()),matched_vs_shuffled=float((corr-shuffle).mean()),
            retrieval=identification(truth,pred),by_target=dict(zip(names,corr.tolist())))
    # Paired intervals use the interventions as sampling units; there are no independent culture replicates in these summaries.
    for name,values in mean_corr.items():
        paired={}
        for comparator in ('H1','pooled_mean','lab_mean','H1_common'):
            difference=values-mean_corr[comparator]
            paired[comparator]=dict(mean=float(difference.mean()),percentiles=np.quantile(difference[boot].mean(axis=1),[.025,.975]).tolist())
        scores[name]['paired']=paired
    # The on-target change is used only to verify source sign and coverage, never as input or feature.
    self_values=[]
    gene_index={g:i for i,g in enumerate(bank['genes'])}
    for i in ins:
        gene=bank['targets'][i]
        if gene in gene_index and np.isfinite(held['effect'][i,gene_index[gene]]):
            self_values.append(float(held['effect'][i,gene_index[gene]]))
    return dict(targets=names,genes=bank['genes'][mask].tolist(),n=len(ins),n_genes=int(mask.sum()),scores=scores,
                on_target_negative=float(np.mean(np.asarray(self_values)<0)) if self_values else None,
                on_target_median=float(np.median(self_values)) if self_values else None,
                single_target_coverage={s:int(bank['single_coverage'][j,ins].sum()) for j,s in enumerate(DEV)})


def read_npz(path):
    with np.load(path,allow_pickle=False) as a:return {k:a[k] for k in a.files}


def outcome_digest(held):
    # NPZ compression differs across operating systems. Hash the labelled assay itself.
    digest = sha256(b'pluripotent-assay-v1\0')
    for key in ('axes_sha256','split','targets','genes'):
        for label in np.asarray(held[key]).reshape(-1):
            digest.update(str(label).encode('utf-8') + b'\0')
        digest.update(b'\0')
    matrix = np.array(held['effect'], dtype='<f4', order='C', copy=True)
    matrix[np.isnan(matrix)] = np.nan
    digest.update(np.asarray(matrix.shape, dtype='<u8').tobytes())
    digest.update(matrix.tobytes())
    return digest.hexdigest()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    cmd=p.add_subparsers(dest='stage',required=True)
    freeze=cmd.add_parser('freeze')
    for k in ('sources','axes','bank','receipt'):freeze.add_argument(k,type=Path)
    for mode in ('select','test'):
        sub=cmd.add_parser(mode)
        for k in ('bank','receipt','held','scores'):sub.add_argument(k,type=Path)
        sub.add_argument('--selection',type=Path,required=True)
    a=p.parse_args()
    if a.stage=='freeze':
        save_bank(a.sources,a.axes,a.bank,a.receipt)
    else:
        held=read_npz(a.held)
        split=held['split'].item()
        if a.stage=='select' and split!='development':raise ValueError('Selection requires the registered development partition')
        metrics=assess(held,read_npz(a.bank),a.receipt)
        metrics['split']=split
        if a.stage=='select':
            eligible=['H1','H1_specific','H1_reliable','lab_mean',*(f'H1_{w:.2f}_reference' for w in BLENDS[1:-1])]
            choice=max(eligible,key=lambda m:metrics['scores'][m]['mean_correlation'])
            dump(a.selection,dict(development='Nourreddine KOLF2.1J',selected=choice,
                                  source_bank_sha256=sha256(a.receipt.read_bytes()).hexdigest(),
                                  development_correlations={m:metrics['scores'][m]['mean_correlation'] for m in eligible}))
        else:
            frozen=load(a.selection)
            if frozen['source_bank_sha256']!=sha256(a.receipt.read_bytes()).hexdigest():raise ValueError('Model selection receipt changed')
            choice=frozen['selected']
        metrics.update(selected=choice,held_content_sha256=outcome_digest(held),
                       selection_sha256=sha256(a.selection.read_bytes()).hexdigest())
        dump(a.scores,metrics)
        print('targets',metrics['n'],'genes',metrics['n_genes'],'selected',choice,
              sorted((round(v['mean_correlation'],4),k) for k,v in metrics['scores'].items()))
