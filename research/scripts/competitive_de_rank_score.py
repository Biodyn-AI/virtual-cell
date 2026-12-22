"""Select once on VALIDATION and score distinct direct-ranking and physical-mean heads on TEST."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
from scipy.stats import false_discovery_control

from competitive_crispri import load,dump
from competitive_de_rank import split_names
from competitive_arc_reference_pds import Profiles,published
from competitive_luan import downstream_correlation,index


def direct_overlap(scores,significant):
    # Mean over tied cutoff orderings prevents donor quantization or H1 frequency ties
    # from granting an advantage to whichever gene happens to come first in the file.
    ranks=[]
    for pred,actual in zip(scores,significant):
        n=int(actual.sum())
        if n==0:ranks.append(0.);continue
        cutoff=np.partition(pred,len(pred)-n)[-n];above=pred>cutoff;ties=pred==cutoff
        hit=float(actual[above].sum())+(n-int(above.sum()))*float(actual[ties].mean())
        ranks.append(hit/n)
    return np.array(ranks)


def frame(p,fc,targets,genes):
    import polars as pl
    return pl.DataFrame({'target':np.repeat(targets,len(genes)),'feature':np.tile(genes,len(targets)),
                         'p_value':p.ravel(),'fdr':false_discovery_control(p.ravel()),'fold_change':fc.ravel()})


def score(raw,bank_path,seal_path,predictions,real,meanfile,split,out,selection,luan=None,corrections=None):
    from competitive_luan_des import official_functions,ANCHORS
    seal=load(seal_path);pred=np.load(predictions,allow_pickle=False);gold=np.load(real,allow_pickle=False)
    with np.load(bank_path,allow_pickle=False) as bank:
        genes=bank['genes'].tolist();targets=bank[split+'_targets'].tolist()
        sc=split in ('validation','oof'); joint='selection_endpoint' in seal
        if sc:
            eligible=seal['methods'];direct_methods=[] if joint else eligible
        else:
            choices=load(selection)
            if choices['freeze_sha256']!=sha256(seal_path.read_bytes()).hexdigest():raise ValueError('Selection from a different bank')
            eligible=[choices['physical']];direct_methods=[] if joint else [choices['direct']]
        if targets!=pred['targets'].tolist() or genes!=pred['genes'].tolist() or set(gold['genes'])!=set(genes):
            raise ValueError('Prediction or observation axes differ')
        means={m:bank[split+'_mean_'+m] for m in eligible}
        priorities={m:bank[split+'_rank_'+m] for m in direct_methods}
        for m in set(eligible+direct_methods):
            for suffix in (('mean',) if joint else ('mean','rank')):
                k=split+'_'+suffix+'_'+m
                if sha256(bank[k].tobytes()).hexdigest()!=seal['arrays'][k]:raise ValueError('Changed frozen candidate')
        # Keep the external KOLF comparator independent of H1 outcomes and candidate rankings.
        if direct_methods:
            train_names=split_names(raw,'Training')
            with np.load(raw/'nour.npz',allow_pickle=False) as source:
                combined=train_names+targets
                ix=np.ix_(index(source['targets'],combined),index(source['genes'],genes))
                donor=source['effect'][ix].astype(float)
                cols={g:i for i,g in enumerate(genes)}
                for i,t in enumerate(combined):
                    if t in cols:donor[i,cols[t]]=np.nan
                training=donor[:len(train_names)];query=donor[len(train_names):]
                count=np.isfinite(training).sum(axis=0)
                center=np.divide(np.nansum(training,axis=0),count,out=np.zeros(len(genes)),where=count>0)
                external=np.abs(np.nan_to_num(query-center))
                missing=~np.isfinite(query).any(axis=1)
                external[missing]=bank[split+'_rank_prior'][missing]
                priorities['external_KOLF']=external
        control=bank['control'];means['unchanged']=np.broadcast_to(control,(len(targets),len(genes)))
    with np.load(meanfile) as true:
        rr=index(true['groups'],['non-targeting',*targets]);cc=index(true['genes'],genes)
        measured=true['mean'][np.ix_(rr,cc)]
    true_ctrl=measured[0];actual=measured[1:];truth=actual-true_ctrl
    pi=np.ix_(index(gold['targets'],targets),index(gold['genes'],genes))
    if sc:p=gold['p'][pi];fc=gold['fc'][pi]
    else:
        p=gold['p_real']
        if corrections is not None:
            with np.load(corrections) as patch:p.ravel()[patch['i_real']]=patch['p_real']
        p=p[pi];fc=gold['fc_real'][pi]
    significant=false_discovery_control(p.ravel()).reshape(p.shape)<.05
    direct={k:direct_overlap(v,significant).tolist() for k,v in priorities.items()}
    pds=published(raw/'arc_cell_eval_066.zip');models={}
    with official_functions(raw/'arc_cell_eval_066.zip') as (types,metric,ns):
        true_de=frame(p,fc,targets,genes)
        for m,values in means.items():
            real_profiles=Profiles(truth,values-control,targets,genes)
            ranks=pds(real_profiles,metric='l1',exclude_target_gene=True)
            de=types.initialize_de_comparison(true_de,frame(pred['p_'+m],pred['fc_'+m],targets,genes))
            ds=metric.de_overlap_metric(de,k=None,metric='overlap',fdr_threshold=.05,sort_by=types.DESortBy.ABS_FOLD_CHANGE)
            metrics=dict(des=[ds[t] for t in targets],pds=[ranks[t] for t in targets],mae=np.abs(values-actual).mean(axis=1).tolist(),
                         pearson=downstream_correlation(truth,values-control,targets,genes).tolist())
            averages={k:float(np.mean(v)) for k,v in metrics.items()}
            parts=[ns['_calc_norm_by_one'](averages[k],ANCHORS[k]) for k in ('des','pds')]
            parts.append(ns['_calc_norm_by_zero'](averages['mae'],ANCHORS['mae']))
            averages['historical_anchor_score']=float(np.maximum(0,parts).mean())
            models[m]=dict(per_target=metrics,summary=averages)
    if sc and joint:
        endpoint=seal['selection_endpoint']
        ranked=sorted(eligible,key=lambda m:(-models[m]['summary'][endpoint],models[m]['summary']['mae'],m))
        dump(selection,dict(physical=ranked[0],endpoint=endpoint,ranking=ranked,validation_ids=targets,
                            freeze_sha256=sha256(seal_path.read_bytes()).hexdigest(),
                            validation_aggregate={m:models[m]['summary'][endpoint] for m in eligible}))
    elif sc:
        physical=max(eligible,key=lambda m:(models[m]['summary']['des'],-models[m]['summary']['mae']))
        rank=max(direct_methods,key=lambda m:np.mean(direct[m]))
        dump(selection,dict(physical=physical,direct=rank,freeze_sha256=sha256(seal_path.read_bytes()).hexdigest(),
                            validation_ids=targets,validation_des={m:models[m]['summary']['des'] for m in eligible},
                            validation_direct={m:float(np.mean(direct[m])) for m in direct_methods}))
    paired={}
    if luan is not None:
        prior=load(luan)
        if prior['targets']!=targets:raise ValueError('H1 comparator axis differs')
        draws=np.random.default_rng(74742).integers(len(targets),size=(5000,len(targets)))
        previous_bulk=load(luan.with_name('competitive_luan_scores.json.gz'))
        def resampled_composite(des,pds,mae):
            av=[np.asarray(v)[draws].mean(axis=1) for v in (des,pds,mae)]
            scaled=[(av[0]-ANCHORS['des'])/(1-ANCHORS['des']),(av[1]-ANCHORS['pds'])/(1-ANCHORS['pds']),1-av[2]/ANCHORS['mae']]
            return np.maximum(0,scaled).mean(axis=0)
        values=models[eligible[0]]['per_target']
        ours=resampled_composite(values['des'],values['pds'],values['mae'])
        for k in ('Luan_V5','centered_tail'):
            delta=np.asarray(models[eligible[0]]['per_target']['des'])-prior['methods'][k]['per_target_des']
            other=previous_bulk['metrics'][k if k=='Luan_V5' else 'centered_tail_nonnegative']
            aggregate=ours-resampled_composite(prior['methods'][k]['per_target_des'],other['pds'],other['mae'])
            paired[k]=dict(gain=float(delta.mean()),interval=np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist(),
                           aggregate_gain=models[eligible[0]]['summary']['historical_anchor_score']-prior['methods'][k]['summary']['historical_anchor_score'],
                           aggregate_interval=np.quantile(aggregate,[.025,.975]).tolist())
    dump(out,dict(targets=targets,models=models,direct_per_target=direct,direct_means={m:float(np.mean(v)) for m,v in direct.items()},
                  paired_des=paired,frozen=sha256(seal_path.read_bytes()).hexdigest(),selected=load(selection)))
    for m,r in models.items():print(m,r['summary'],flush=True)
    print('direct',{m:round(float(np.mean(v)),5) for m,v in direct.items()},flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('raw','bank','seal','predictions','real','means'):cli.add_argument(key,type=Path)
    cli.add_argument('split',choices=('oof','validation','test'))
    for key in ('output','selection'):cli.add_argument(key,type=Path)
    cli.add_argument('--luan',type=Path);cli.add_argument('--corrections',type=Path)
    a=cli.parse_args();score(a.raw,a.bank,a.seal,a.predictions,a.real,a.means,a.split,a.output,a.selection,a.luan,a.corrections)
