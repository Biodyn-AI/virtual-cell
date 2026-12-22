"""Transfer gene-fitness forecasts with exactly four local organoid screens."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from organoid_assay_bridge import ridge, project, CURRENT, ADHERENT, SANGER
from organoid_fitness_score import patient_means
from organoid_recipient_calibration_return import eligible
from organoid_trplet import digest
from organoid_trplet_score import axis_map, forecast_file
from organoid_weke import run as weke_run


STUDY='2026-12-05-organoid-fewshot-v3'
BRIDGE='2026-12-05-organoid-assay-bridge'


def calibration_blocks(ids):
    if len(set(ids))!=len(ids) or len(ids)%4:raise ValueError('Expected disjoint complete groups of four unique donors')
    return np.argsort([hashlib.sha256(str(x).encode()).hexdigest() for x in ids]).reshape(-1,4)


def tune_offset(residual):
    grid=np.array([0.,.25,.5,.75,1.]);loss=np.zeros(len(grid))
    for i in range(len(residual)):
        shift=np.nanmean(np.delete(residual,i,axis=0),axis=0)
        loss+=np.nanmean(abs(residual[i]-grid[:,None]*shift),axis=1)
    return grid[np.argmin(loss)]


def shrink_offset(residual,reference,genes):
    if residual.shape!=(4,len(genes)) or len(reference)!=len(genes):raise ValueError('Expected exactly four recipient screens on the same genes')
    return _cross_gene_offset(residual,reference,genes)


def _cross_gene_offset(residual,reference,genes):
    # The internal three-donor fit is used only to choose the final four-donor parameters.
    observed=np.isfinite(residual).sum(0); mean=np.nanmean(residual,axis=0); var=np.nanvar(residual,axis=0,ddof=1)
    if np.any(observed<2):raise ValueError('Need two or more gene measurements in every four-screen fit')
    fold=np.array([int(hashlib.sha256(str(g).encode()).hexdigest()[:8],16)%5 for g in genes]);offset=np.zeros(len(genes))
    # Gene strata are defined using only external references before looking at local responses.
    stratum=np.digitize(reference[:,0],np.quantile(reference[:,0],[1/3,2/3]))*3+np.digitize(reference[:,-1],np.quantile(reference[:,-1],[1/3,2/3]))
    for n in range(5):
        learn=fold!=n;test=~learn
        if not test.any():continue
        mu=reference[learn].mean(0);scale=np.maximum(reference[learn].std(0),1e-6)
        x=np.clip((reference-mu)/scale,-6,6);y=mean[learn];level=y.mean()
        coefficient=np.linalg.solve(x[learn].T@x[learn]+np.eye(x.shape[1])*10,x[learn].T@(y-level))
        smooth=level+x@coefficient
        # Across genes of comparable typical effect and variability, estimate the
        # variation of true lab offsets after subtracting their sampling variance.
        for s in np.unique(stratum[test]):
            same=learn & (stratum==s)
            if same.sum()<10:same=learn
            take=test & (stratum==s);pool=var[same].mean()
            noise=((observed-1)*var+8*pool)/(observed+7)/observed
            spread=max(0.,np.mean((mean[same]-smooth[same])**2-noise[same]))
            w=np.divide(spread,spread+noise[take],out=np.zeros(take.sum()),where=(spread+noise[take])>0)
            offset[take]=smooth[take]+w*(mean[take]-smooth[take])
    return offset


def read_inputs(root):
    a=root/'analyses'; local=a/CURRENT; native=a/SANGER
    with np.load(local/'training.npz') as b,np.load(a/'2026-11-30-organoid-assay/queries.npz') as q:
        rna=q['genes'];targets=b['genes']; cal=b['cal_models']; held=b['held_models'];held=held[held!='ACH-003330']; dev=b['train_y']; bu=b['units'][:len(dev)]
        def broad(ids):
            j=axis_map(q['ids'],ids);return (ids,b['groups'][axis_map(b['ids'],ids)],q['tissue'][j],q['expr'][j])
        cohorts={'btrain':broad(cal),'dome':broad(held)}
    with np.load(a/ADHERENT/'query.npz') as q:
        roster=pd.read_csv(a/ADHERENT/'roster.csv').set_index('ModelID').loc[q['ids']];take=roster.primary.to_numpy()
        cohorts['adherent']=(q['ids'][take],roster.PatientID.to_numpy(str)[take],q['tissues'][take],np.log2(1+q['tpm'][take][:,axis_map(q['genes'],rna)]).astype('f4'))
    with np.load(native/'org_inputs.npz') as b:
        ids=b['ids'];p=b['patient'];held=b['held'];keep,info=eligible(root,ids,p,held,local); ix=axis_map(b['genes'],rna);sx=b['expr'][:,ix];t=b['tissue']
        for name,rows in [('strain',keep&~held),('sanger',keep&held)]:cohorts[name]=(ids[rows],p[rows],t[rows],sx[rows])
        su=np.unique(p[keep&~held]);sy=patient_means(b['y'][keep[~held]][:,axis_map(b['genes'],targets)],p[keep&~held],su)
    return rna,targets,cohorts,{'broad':(bu,dev),'sanger':(su,sy)}


def weke(root):
    folder=root/'analyses'/STUDY;folder.mkdir(exist_ok=True)
    rna,targets,cohorts,_=read_inputs(root)
    existing=json.loads((root/'analyses/2026-12-05-weke/query-overlap.json').read_text());meta=root/'source-archives/2026-12-05-broad-organoid-cohort-metadata'
    registry=pd.DataFrame(json.loads((meta/'depmap_model_metadata.json').read_text()))
    exclude=set(existing['blocked_reference_models']);mapped=pd.read_csv(meta/'sanger_passport_to_current_broad_patient.csv',keep_default_na=False)
    sanger_dev=set(cohorts['strain'][1]);patients=set(mapped.loc[mapped.SangerPatientID.isin(sanger_dev)&mapped.PatientID.ne(''),'PatientID'])
    exclude.update(registry.loc[registry.PatientID.isin(patients),'ModelID'])
    # Restrict WEKE to identified conventional cell lines, removing even unrelated
    # same-lab organoid outcomes that sit outside this four-screen budget.
    allowed=set(registry.loc[registry.ModelType.eq('Cell Line'),'ModelID'])-exclude
    data=folder/'queries.npz'
    if not data.exists():
        np.savez_compressed(data,genes=rna,out_genes=targets,rna=np.exp2(np.vstack([v[3] for v in cohorts.values()]).astype(float))-1,
                ids=np.array([key+'/'+str(i) for key,v in cohorts.items() for i in v[0]]),known_models=np.array(sorted(allowed)),excluded_models=np.array(sorted(exclude)))
    source=root/'source-archives/2026-12-05-weke/ihor1-originals'
    weke_run(source,data,folder/'weke')


def native_trplet(studies,cohorts,genes):
    public=studies/'2026-12-05-organoid-trplet'; adh=studies/ADHERENT/'trplet'
    rows={}
    for variant,old in [('original',public),('scrubbed',public/'scrubbed')]:
        symbols,_,ids,values=forecast_file(old,'all');newdir=adh/('canonical' if variant=='original' else 'scrubbed')
        seal=json.loads((newdir/'new_organoid_seal.json').read_text());newpath=newdir/'new_organoid_predictions.npz'
        if digest(newpath)!=seal['forecast_sha256']:raise ValueError('Changed TrPLet forecasts')
        with np.load(newpath) as new:
            for k,(models,_,_,_) in cohorts.items():
                g,i,v=(new['genes'],new['ids'],new['p']) if k=='adherent' else (symbols,ids,values)
                valid=np.isin(genes,g);out=np.full((len(models),len(genes)),np.nan,dtype='f4')
                out[:,valid]=v[np.ix_(axis_map(i,models),axis_map(g,genes[valid]))];rows[k,variant]=out
    return rows


def build_priors(root):
    a=root/'analyses'; dest=a/STUDY; bridge=a/BRIDGE; rna,targets,cohorts,truth=read_inputs(root)
    prior=a/'2026-11-30-organoid-assay/priors.npz'; ctrl=a/'2026-11-30-fitness-transfer/inputs.npz'; matched=pd.read_csv(bridge/'paired_cells.csv')
    checks=json.loads((bridge/'seal.json').read_text())
    if digest(bridge/'paired_cells.csv')!=checks['files']['paired_cells.csv']:raise ValueError('Conventional matched pairs changed')
    with np.load(bridge/'broad.npz') as b,np.load(dest/'weke/native-forecasts.npz') as w:genes=b['genes'][np.isin(b['genes'],w['genes'])]
    with np.load(prior) as z,np.load(ctrl) as c:
        cg=c['genes'];pg=z['genes'];matched_b=axis_map(z['line_ids'],matched.BROAD_ID); matched_s=axis_map(c['cells'],matched.cell)
        by=z['ly'][np.ix_(matched_b,axis_map(pg,genes))];sy=c['paired'][np.ix_(matched_s,axis_map(cg,genes))]
        bx=z['lx'][matched_b];supported=np.isin(cg,rna);sx=c['expr'][matched_s][:,supported]/np.log(2)
        references={'broad':(bx,by,pg),'sanger':(sx,sy,cg[supported])}
    with np.load(dest/'weke/native-forecasts.npz') as w:
        wi=w['ids']; gi=axis_map(w['genes'],genes)
        wbank={k:w[k][:,gi] for k in ('original_effect','donor_clean_effect','original_p','donor_clean_p')}
    trp=native_trplet(a,cohorts,genes); rosters={}; banks={}; labels={}; ref={}; params={}
    outcome_idx=axis_map(targets,genes)
    for site,querygroups,other in [('broad',('btrain','adherent','dome'),'sanger'),('sanger',('strain','sanger'),'broad')]:
        dev_key='strain' if other=='sanger' else 'btrain';source_ids,opposite_y=truth[other]
        ox=patient_means(cohorts[dev_key][3],cohorts[dev_key][1],source_ids);oy=opposite_y[:,outcome_idx]
        stat_x,stat_y,stat_genes=references[site]
        with np.load(bridge/(site+'.npz')) as b:
            order=axis_map(b['genes'],genes);fit={k:b[k][order] for k in ('target','slope','source')}
        om=np.nanmedian(oy,0);osd=np.nanstd(oy,0);ref[site]=np.column_stack((fit['target'],project(om,fit),om,fit['source'],np.std(stat_y,0),osd))
        for key in querygroups:
            ids,groups,tissues,x=cohorts[key];units=np.unique(groups);rosters[key]=units;labels[key]=pd.Series(tissues,index=groups).groupby(level=0).first().loc[units].to_numpy(dtype=str)
            opposite=ridge(ox,oy,x); projected=project(opposite,fit); native=ridge(stat_x,stat_y,x[:,axis_map(rna,stat_genes)])
            v={'bridge':projected,'conventional_ridge':native,'opposite_ridge':opposite,'ensemble':.5*(native+projected),
               'conventional_median':np.broadcast_to(fit['target'],native.shape),'opposite_median':np.broadcast_to(om,native.shape)}
            wr=axis_map(wi,[key+'/'+i for i in ids]);v.update({'weke_'+k:(-1 if k.endswith('_p') else 1)*p[wr] for k,p in wbank.items()})
            v.update({'trplet_'+name:trp[key,name] for name in ('original','scrubbed')})
            banks[key]={name:patient_means(value,groups,units) for name,value in v.items()}
            params[key]=patient_means(x,groups,units)
    return genes,rosters,labels,ref,banks,params,{s:t[1][:,outcome_idx] for s,t in truth.items()}

def freeze(root):
    from organoid_recipient_calibration import kernels, local_ridge
    folder=root/'analyses'/STUDY;seal=folder/'seal.json'
    if seal.exists():raise ValueError('Forecasts already frozen')
    genes,ids,tissue,features,allbanks,rna,outcomes=build_priors(root);info={};files={}
    for key in ('adherent','dome','sanger'):
        site='sanger' if key=='sanger' else 'broad';dev='strain' if site=='sanger' else 'btrain'
        train=allbanks[dev];test=allbanks[key];y=outcomes[site]
        if y.shape!=(len(ids[dev]),len(genes)):raise ValueError('Training donor axes disagree')
        # Eligibility uses only availability across historical controls. Numeric calibration
        # of every predictor below receives exactly the rows in the selected four-person block.
        full=np.isfinite(y).all(0)
        for name in train:
            if not name.startswith('trplet'):
                full &= np.isfinite(train[name]).all(0)&np.isfinite(test[name]).all(0)
        shared=full.copy()
        for n in ('trplet_original','trplet_scrubbed'):shared &= np.isfinite(train[n]).all(0)&np.isfinite(test[n]).all(0)
        if full.sum()<10000 or shared.sum()<3000:raise ValueError('Insufficient common panels')
        axis=genes[full];shared=shared[full]; prior=features[site][full]; y=y[:,full];ts={n:v[:,full] for n,v in train.items()};held={n:v[:,full] for n,v in test.items()}
        groups=calibration_blocks(ids[dev]);offsets={};base_for={};ridge_stack=[];selected=[]
        for block in groups:
            calibration=y[block];rna4=rna[dev][block];base=ts['ensemble'][block];res=calibration-base
            adjust=shrink_offset(res,prior,axis);mean=np.mean(calibration,0);median=np.median(calibration,0);zero=np.zeros(len(axis))
            record={}
            def store(name,parent,offset):
                if name in base_for and base_for[name]!=parent:raise ValueError('Block-specific base should be stored separately')
                base_for[name]=parent;record[name]=np.asarray(offset,dtype='f4')
            store('four_empirical_bayes','ensemble',adjust);store('four_empirical_bayes_static','zero',base.mean(0)+adjust)
            store('four_mean','zero',mean);store('four_median','zero',median)
            gram,cross,_=kernels(rna4,rna[key]);ridge_stack.append(local_ridge(calibration,gram,cross,4.).astype('f4'))
            store('four_rna_ridge','local_ridge',zero)
            best_loss=np.inf;selection=None
            for name in ts:
                allowed=shared if name.startswith('trplet') else np.ones(len(axis),dtype=bool)
                pred=ts[name][block][:,allowed];error=calibration[:,allowed]-pred
                for label,w in [('zero',0),('quarter',.25),('half',.5),('three_quarters',.75),('full',1.),('loo_weight',tune_offset(error))]:
                    off=zero.copy();off[allowed]=w*np.mean(error,0);store(name+'_'+label,name,off)
                off=zero.copy();off[allowed]=np.median(error,0);store(name+'_median_offset',name,off)
                # Local leave-one-out chooses expert and offset jointly using all four donors.
                if name.startswith('trplet') or name.startswith('weke_original'):continue
                for w in (0.,.25,.5,.75,1.):
                    loss=np.mean([abs(error[i]-w*np.mean(np.delete(error,i,0),0)).mean() for i in range(4)])
                    if loss<best_loss:best_loss=loss;selection=(name,w)
            selected.append(selection)
            for name,value in record.items():offsets.setdefault(name,[]).append(value)
        methods=list(offsets);parents=list(test)
        path=folder/(key+'.npz');np.savez_compressed(path,genes=axis,shared=shared,ids=ids[key],tissues=tissue[key],blocks=ids[dev][groups],
                base_kinds=parents,bases=np.array([held[n] for n in parents],dtype='f4'),methods=methods,base_for=[base_for[n] for n in methods],
                offsets=np.stack([offsets[n] for n in methods]).astype('f4'),local_ridge=np.stack(ridge_stack),
                chosen_name=np.array([n for n,_ in selected]),chosen_weight=np.array([v for _,v in selected]))
        files[path.name]=digest(path);info[key]=dict(targets=len(axis),shared=int(shared.sum()),patients=len(ids[key]),groups=len(groups),recipient_training_screens_per_fit=4,base_forecasts=len(methods)+1)
    record=dict(utc=datetime.now(timezone.utc).isoformat(),source_only_weke=json.loads((folder/'weke/native-seal.json').read_text()),files=files,cohorts=info,
                source_bridge_sha256=digest(root/'analyses'/BRIDGE/'seal.json'),training_source_model_utc='as frozen in the coupled source bridge')
    seal.write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('stage',choices=['weke','freeze']);cli.add_argument('root',type=Path);args=cli.parse_args()
    (weke if args.stage=='weke' else freeze)(args.root)
