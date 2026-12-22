"""Choose organoid assay anchor and query-specific correction inside four local donors."""
import argparse
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

from organoid_assay_bridge import ridge
from organoid_fewshot_v3 import STUDY, _cross_gene_offset, build_priors, calibration_blocks, tune_offset
from organoid_fewshot_v3_score import comparison
from organoid_trplet import digest
from organoid_trplet_score import axis_map


def choose_weights(observed,conventional,empirical,deviation):
    grid=[0.,.25,.5,.75,1.]
    a=min(grid,key=lambda v:np.mean(abs(observed-((1-v)*conventional+v*empirical))))
    static=(1-a)*conventional+a*empirical
    original=abs(observed-static).mean(1);gamma=0.;best=original.mean()
    for w in (.5,1.):
        loss=abs(observed-static-w*deviation).mean(1)
        if (loss<original).sum()>=3 and loss.mean()<best:
            gamma=w;best=loss.mean()
    return a,gamma


def group_fit(y,base,anchor,ref,genes):
    conventional=[];empirical=[];deviation=[]
    for held in range(4):
        train=np.arange(4)!=held
        b=base[train];v=y[train]
        conventional.append(anchor+.25*(np.mean(v,0)-anchor));empirical.append(np.mean(b,0)+_cross_gene_offset(v-b,ref,genes));deviation.append(base[held]-b.mean(0))
    a,w=choose_weights(y,np.array(conventional),np.array(empirical),np.array(deviation))
    fixed=anchor+.25*(y.mean(0)-anchor);emp=base.mean(0)+_cross_gene_offset(y-base,ref,genes)
    static=(1-a)*fixed+a*emp
    return a,w,static,base.mean(0)


def refine(root):
    a=root/'analyses';study=a/STUDY;dest=study/'refinement';dest.mkdir(exist_ok=True)
    if (dest/'seal.json').exists():raise ValueError('Refined predictions already frozen')
    genes,ids,tissue,features,inputs,rna,outcomes=build_priors(root);checks={};cohort_meta={}
    ctrl=root/'source-archives/2026-12-05-broad-nextgen-index/control_433_gene_mean.npz'
    with np.load(ctrl) as b:control=b['mean'][axis_map(b['symbol'],genes)]
    for site,dev,received in [('broad','btrain',['adherent','dome']),('sanger','strain',['sanger'])]:
        with np.load(study/(received[0]+'.npz')) as b:axis=b['genes'];shared=b['shared']
        j=axis_map(genes,axis);cuts=calibration_blocks(ids[dev]);limit=len(cuts)//2
        use=cuts[limit:].ravel();rows=outcomes[site][:,j];src={k:v[:,j] for k,v in inputs[dev].items()}
        local=control[j] if site=='broad' else src['conventional_median'][0];ref=features[site][j]
        choices=[];static=[];center=[]
        for block in cuts:
            aw,g,p,b=group_fit(rows[block],src['ensemble'][block],local,ref,axis);choices.append([aw,g]);static.append(p);center.append(b)
        weights=np.asarray(choices);static=np.array(static);center=np.array(center)
        for name in received+[site+'_development']:
            development=name.endswith('development');target=src['ensemble'][use] if development else inputs[name]['ensemble'][:,j]
            units=ids[dev][use] if development else ids[name];weights_=weights[:limit] if development else weights
            count=len(weights_);args=dict(genes=axis,shared=shared,ids=units,blocks=ids[dev][cuts[:count]],weights=weights_,
                 static=static[:count],deviation=target[None]-center[:count,None],development=development)
            if development:
                # Freeze a common bank of simple competing calibration rules for the
                # permanently disjoint development groups. Only the four rows per fit enter.
                rivals={};groups=cuts[:limit];xte=rna[dev][use]
                for block in groups:
                    truth=rows[block];f=src['ensemble'][block];estimate=_cross_gene_offset(truth-f,ref,axis)
                    def add(k,v):rivals.setdefault(k,[]).append(np.broadcast_to(v,(len(use),len(axis))).astype('f4'))
                    add('old_eb_static',f.mean(0)+estimate);add('old_eb',src['ensemble'][use]+estimate)
                    add('four_median',np.median(truth,0));add('four_mean',truth.mean(0));add('four_rna',ridge(rna[dev][block],truth,xte))
                    for k,v in {**src,'large_local':np.broadcast_to(local,rows.shape),'433_control':np.broadcast_to(control[j],rows.shape)}.items():
                        ok=shared if k.startswith('trplet') else np.ones(len(axis),dtype=bool)
                        err=truth[:,ok]-v[block][:,ok];offset=np.zeros(len(axis));offset[ok]=err.mean(0)
                        for lbl,w in [('zero',0),('quarter',.25),('half',.5),('three_quarters',.75),('full',1),('by_four',tune_offset(err))]:add(k+'_'+lbl,v[use]+w*offset)
                # Preserve independent predictions without repeating a group-invariant matrix in the combined report.
                for k,v in rivals.items():
                    path=dest/(name+'__'+k+'.npz');np.savez_compressed(path,p=np.array(v,dtype='f4'));checks[path.name]=digest(path)
                args.update(development_rows=use)
            p=dest/(name+'.npz');np.savez_compressed(p,**args);checks[p.name]=digest(p)
            cohort_meta[name]=dict(development=development,calibration_blocks=count,held_patients=len(units),zero_donor_overlap=not bool(set(ids[dev][cuts[:count]].ravel())&set(units)))
            if not cohort_meta[name]['zero_donor_overlap']:raise ValueError('Recipient overlaps its calibration blocks')
    (dest/'seal.json').write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),files=checks,cohorts=cohort_meta),indent=2)+'\n')


def score(root):
    from organoid_fewshot_v3 import read_inputs
    from organoid_fewshot_v3_score import extract
    study=root/'analyses'/STUDY;dest=study/'refinement';seal=json.loads((dest/'seal.json').read_text())
    if any(digest(dest/k)!=h for k,h in seal['files'].items()):raise ValueError('Refined prediction changed')
    _,all_genes,_,dev_out=read_inputs(root);report={}
    with np.load(study/'mae_by_donor_and_group.npz') as old:
        for name,meta in seal['cohorts'].items():
            dev=meta['development'];site='sanger' if name.startswith('sanger') else 'broad'
            with np.load(dest/(name+'.npz')) as b:
                genes=b['genes']; ids=b['ids'];blocks=b['blocks'];shared=b['shared'];w=b['weights'];static=b['static'];deviation=b['deviation'];individual=static[:,None]+w[:,1,None,None]*deviation
            if dev:
                ids0,y0=dev_out[site];y=y0[np.ix_(axis_map(ids0,ids),axis_map(all_genes,genes))]
            else:
                y,_,_,g,i,_,_,_=extract(root,name);np.testing.assert_array_equal(g,genes);np.testing.assert_array_equal(i,ids)
            for panel,keep in [('large',np.ones(len(genes),dtype=bool)),('published',shared)]:
                g=keep & np.isfinite(y).all(0);actual=y[:,g]
                def loss(v):return np.array([np.mean(abs(x[:,g]-actual),1) for x in v])
                mine=loss(individual);base=loss(np.broadcast_to(static[:,None],individual.shape))
                if dev:
                    metrics={}
                    for f in dest.glob(name+'__*.npz'):
                        meth=f.stem.split('__')[1]
                        if meth.startswith('trplet_') and panel=='large':continue
                        with np.load(f) as z:metrics[meth]=loss(z['p'])
                else:
                    endpoint=name+'_'+panel;metrics=dict(zip(old[endpoint+'_methods'],old[endpoint+'_losses']))
                metrics['matched_refined_static']=base;strict={k:v for k,v in metrics.items() if not k.startswith(('trplet_original','weke_original'))}
                report[name+'_'+panel]=dict(genes=int(g.sum()),donors=ids.tolist(),blocks=blocks.tolist(),weights=w.tolist(),new_mae=float(mine.mean()),new_by_donor=mine.mean(0).tolist(),new_by_group=mine.mean(1).tolist(),methods=len(strict)+1,
                    strict=comparison(mine,strict),all=comparison(mine,metrics),static=comparison(mine,{'matched_refined_static':base}),rivals={k:float(v.mean()) for k,v in metrics.items()})
    with gzip.open(dest/'scores.json.gz','wt') as f:json.dump(report,f,allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['freeze','score']);p.add_argument('root',type=Path);args=p.parse_args();(refine if args.stage=='freeze' else score)(args.root)
