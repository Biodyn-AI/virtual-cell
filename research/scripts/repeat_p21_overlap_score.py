"""Issue outcome-independent weights, then compare registered native clearance contrasts among overlapping cells."""
import io
import json
from pathlib import Path
import sys
import numpy as np
from repeat_p21_barr_issue import remote
from repeat_p21_paired_radiation_score import DEGRON_PAIRS
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def issue(folder,adapter):
    primary=folder.parent/'p21_paired_5gy';packets=json.loads((primary/'earlier.json').read_text());source=Path(__file__).with_name('repeat_p21_degron_overlap.py');report={}
    for clock in ('20','24'):
        lists=[[],[],[]];groups=[];hashes=[]
        for k,line in enumerate(('wt','pip')):
            g=f'darmstadt_{line}_{clock}';path=primary/(g+'_early.npz')
            if digest(path)!=packets[g]['packet']:raise ValueError(g)
            hashes.append(digest(path))
            with np.load(path) as x:
                for a,key in zip(lists,('ids','early','upstream'),strict=True):a.append(x[key])
                groups.append(np.full(len(x['ids']),k))
        ids,z,u=[np.concatenate(v) for v in lists];group=np.concatenate(groups);out=folder/(clock+'.npz');s=io.BytesIO();np.savez_compressed(s,ids=ids,early=z,upstream=u,group=group)
        if len(set(ids))!=len(ids):raise ValueError('Receiver IDs must be unique')
        if not out.exists():
            packet=remote(adapter,source.read_text(),s.getvalue())
            with np.load(io.BytesIO(packet)) as b:
                np.testing.assert_array_equal(b['ids'],ids);np.testing.assert_array_equal(b['group'],group)
                if not np.all((b['weight']>0)&(b['weight']<=1)):raise ValueError('Invalid overlap weights')
            out.write_bytes(packet)
        with np.load(out) as b:
            w=b['weight'];counts={}
            for k,line in enumerate(('wt','pip')):
                weight=w[group==k];counts[line]=dict(n=len(weight),effective=float(weight.sum()**2/np.sum(weight**2)),weight_range=[float(weight.min()),float(weight.max())])
            report[clock]=dict(sources=hashes,sha256=digest(out),cells=counts,before=b['before'].tolist(),after=b['after'].tolist())
    save_json(folder/'issued.json',dict(worker=digest(source),plan=digest(folder/'registration.md'),main_results_present=(primary/'held_results.json').exists(),clocks=report))


def score(folder):
    primary=folder.parent/'p21_paired_5gy';earlier=json.loads((folder/'issued.json').read_text());seal=json.loads((folder/'issue_restore.json').read_text());held=json.loads((primary/'held_results.json').read_text());results={}
    if seal['issued']!=digest(folder/'issued.json'):raise ValueError('Unauthenticated early weights')
    for clock,record in earlier['clocks'].items():
        path=folder/(clock+'.npz')
        if digest(path)!=record['sha256']:raise ValueError(clock)
        with np.load(path) as source:weights=source['weight'];ids=source['ids'];group=source['group']
        cohorts={};repeats={};rng=np.random.default_rng(82028)
        for k,line in enumerate(('wt','pip')):
            g=f'darmstadt_{line}_{clock}';endpoint=primary/(g+'_outcomes.npz');xfile=primary/(g+'_early.npz')
            if digest(xfile)!=record['sources'][k] or digest(endpoint)!=held['groups'][g]['outcome']:raise ValueError(g)
            with np.load(xfile) as x,np.load(endpoint) as y,np.load(primary/(g+'_degron.npz')) as d:
                for b in (x,y,d):np.testing.assert_array_equal(b['ids'],ids[group==k])
                seen=y['observed'];z=x['early'];span=np.ptp(np.percentile(z,[10,90],axis=1),axis=0);nz=span[span>0];floor=max(1e-10,.1*np.median(nz)) if len(nz) else 1.;err=abs(d['values'][seen]-y['target'][seen,None])/np.maximum(span[seen,None],floor);names=d['names'].tolist()
                delta=np.column_stack([err[:,names.index(off)]-err[:,names.index(on)] for on,off in DEGRON_PAIRS.values()]);w_all=weights[group==k];w=w_all[seen];gain=np.average(delta,axis=0,weights=w);batches=[]
                for _ in range(50):
                    ind=rng.integers(len(w),size=(40,len(w)));batches.append(np.sum(delta[ind]*w[ind,None],axis=1)/np.sum(w[ind],axis=1)[:,None])
                re=np.vstack(batches);repeats[line]=re;cohorts[line]=dict(observed=int(sum(seen)),issued=len(seen),observed_weight_fraction=float(w.sum()/w_all.sum()),paired=dict(zip(DEGRON_PAIRS,[dict(gain=float(v),conditional_95=q.tolist()) for v,q in zip(gain,np.percentile(re,[2.5,97.5],axis=0).T,strict=True)],strict=True)))
        dif=repeats['wt']-repeats['pip'];interaction={k:dict(wild_type_minus_mutant=float(cohorts['wt']['paired'][k]['gain']-cohorts['pip']['paired'][k]['gain']),conditional_95=np.percentile(dif[:,i],[2.5,97.5]).tolist()) for i,k in enumerate(DEGRON_PAIRS)}
        results[clock]=dict(cohorts=cohorts,genotype_interaction=interaction,between_preparation_95=None)
    save_json(folder/'held_results.json',dict(issue=digest(folder/'issued.json'),parent_issue=held['issue'],clocks=results))


if __name__=='__main__':
    args=sys.argv[1:];folder=Path(args[1])
    if args[0]=='issue':issue(folder,Path(args[2]))
    else:score(folder)
