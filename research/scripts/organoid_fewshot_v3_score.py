"""Evaluate four-donor laboratory calibration with separate donor and group uncertainty."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np

from organoid_nomination_v2_score import cohort as nomination_cohort
from organoid_nomination_v2 import STUDY as NOMINATIONS
from organoid_fewshot_v3 import STUDY
from organoid_trplet import digest
from organoid_trplet_score import axis_map


def comparison(mine,rivals):
    groups,donors=mine.shape;names=list(rivals);bank=np.stack(list(rivals.values()))
    best=int(bank.mean((1,2)).argmin());rng=np.random.default_rng(5155116);samples=4000
    gw=rng.multinomial(groups,np.full(groups,1/groups),samples)/groups
    dw=rng.multinomial(donors,np.full(donors,1/donors),samples)/donors
    result=dict(best=names[best],best_mae=float(bank[best].mean()),gain=float(bank[best].mean()-mine.mean()),rank=1+int(np.sum(bank.mean((1,2))<mine.mean()-1e-12)))
    delta=bank-mine
    two=np.einsum('mdg,bd,bg->bm',delta,gw,dw,optimize=True).min(1)
    for key,values in [('two_way',two),('donor_only',dw@delta.mean(1).T),('group_only',gw@delta.mean(2).T)]:
        x=values.min(1) if values.ndim==2 else values
        result[key+'_ci95']=np.quantile(x,[.025,.975]).tolist()
    result['omitting_one_group_gain']=[float(np.delete(delta,i,axis=1).mean((1,2)).min()) for i in range(groups)]
    return result


def centered(x,tissues):
    result=x.copy()
    for group in np.unique(tissues):
        take=tissues==group;result[take]-=result[take].mean(0)
    return result


def extract(root,name):
    a=root/'analyses'; study=a/STUDY
    with np.load(study/(name+'.npz')) as b,np.load(study/(name+'_extra.npz')) as e:
        genes=b['genes'];ids=b['ids'];tissue=b['tissues'];blocks=b['blocks'];shared=b['shared'];base=dict(zip(b['base_kinds'],b['bases']));offsets=b['offsets'];local=b['local_ridge']
        methods=b['methods'].tolist();parent=b['base_for'].tolist();chosen=b['chosen_name'].tolist();weight=b['chosen_weight']
        extra_names=e['methods'].tolist();es=e['offsets'];ep=e['parents'];eb=e['bases'];np.testing.assert_array_equal(e['genes'],genes)
    if np.isfinite(local).all()==False:raise ValueError('Nonfinite local ridge component')
    g,_,_,units,_,actual,_=nomination_cohort(a,a/NOMINATIONS,name)
    y=actual[np.ix_(axis_map(units,ids),axis_map(g,genes))]
    valid=np.isfinite(y).all(0);zero=np.zeros((len(ids),len(genes)),dtype='f4')
    byname={m:i for i,m in enumerate(methods)}
    def estimates():
        for i,k in enumerate(methods):
            which=parent[i];component=local if which=='local_ridge' else (zero if which=='zero' else base[which])[None]
            yield k,component+offsets[i,:,None,:]
        cv=[]
        for i,(p,w) in enumerate(zip(chosen,weight)):
            label={0.:'zero',.25:'quarter',.5:'half',.75:'three_quarters',1.:'full'}[w]
            cv.append(base[p]+offsets[byname[p+'_'+label],i])
        yield 'four_loo_select_expert_and_weight',np.array(cv)
        for i,k in enumerate(extra_names):yield k,eb[ep[i]][None]+es[i,:,None,:]
    return y,valid,shared,genes,ids,tissue,blocks,estimates


def score(root):
    study=root/'analyses'/STUDY;seal=json.loads((study/'seal.json').read_text());ex=json.loads((study/'additional_seal.json').read_text())
    if ex['main_seal']!=digest(study/'seal.json') or any(digest(study/n)!=h for n,h in (seal['files']|ex['files']).items()):raise ValueError('Prediction freeze changed')
    report={};candidate='four_empirical_bayes'; matrices={}
    for name in ('adherent','dome','sanger'):
        y,valid,shared,genes,ids,tissues,blocks,estimates=extract(root,name)
        for panel,select in [('large',valid),('published',valid & shared)]:
            actual=y[:,select];cy=centered(actual,tissues);scale_y=np.linalg.norm(cy);losses={};corr={}
            # Every offset is constant across the test donors; within-tissue centering
            # removes it. Cache correlations only when the donor-varying input is identical.
            for k,values in estimates():
                if panel=='large' and k.startswith('trplet_'):continue
                if not np.isfinite(values[:,:,select]).all():raise ValueError('Nonfinite predictions for '+k)
                losses[k]=np.stack([np.mean(np.abs(actual-v[:,select]),axis=1) for v in values])
                # Identically constituted donors sharing a static term can pick up a few
                # float32 ULPs. Center in float64 and treat numerical zero as zero.
                cor=[]
                for v in values:
                    cp=centered(v[:,select].astype(float),tissues);den=np.linalg.norm(cp)*scale_y
                    cor.append(float((cp*cy).sum()/den) if den>1e-8 else 0.)
                corr[k]=float(np.mean(cor))
            mine=losses[candidate];unfair={k for k in losses if k.startswith(('trplet_original','weke_original'))}
            strict={k:v for k,v in losses.items() if k!=candidate and k not in unfair}
            summary=comparison(mine,strict)
            descriptive=comparison(mine,{k:v for k,v in losses.items() if k!=candidate})
            methods={k:dict(mae=float(v.mean()),per_group=v.mean(1).tolist(),per_donor=v.mean(0).tolist(),within_tissue=corr[k]) for k,v in losses.items()}
            key=name+'_'+panel;report[key]=dict(genes=int(select.sum()),donors=ids.tolist(),calibration_blocks=blocks.tolist(),methods=methods,
                  strict_methods=len(strict)+1,including_exposed=len(losses),primary=candidate,strict=summary,all=descriptive,
                  chosen_static=comparison(mine,{'four_empirical_bayes_static':losses['four_empirical_bayes_static']}))
            matrices[key+'_losses']=np.array(list(losses.values())); matrices[key+'_methods']=np.array(list(losses))
    np.savez_compressed(study/'mae_by_donor_and_group.npz',**matrices)
    with gzip.open(study/'scores.json.gz','wt') as f:json.dump(report,f,allow_nan=False)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('root',type=Path);score(a.parse_args().root)
