"""Study 889. Authenticate prediction banks before measuring CD4 error."""
import csv
from datetime import datetime, timezone
import gzip
import itertools
import json
import sys
import time

import numpy as np
from scripts import systems_protein_cd8 as model
from scripts import systems_protein_cd8_inputs as inputs
from scripts import systems_protein_cd8_dpt as dpt
from scripts import five_expected_rank_run as prior

ROOT=inputs.ROOT
MODELS='ea5f466b80dcb0fcb363b6bd3cff67c7e7e175e09b6396112e6ca786dc07c578'
PUBLIC='547c13c7b23d4bf57bd45c5c1875f0e356fe86c29d3653eda1713d8f865f8c57'
DPT='1f72fd8ae371b43b851eab7d94d0af0b7d4eba152a8df9a5f27a1cec4ebf538d'
RECOVERY='f0c0f43ddcebc34f488381d5bb220220b9d56d612a23bf353695b9df8bab94d1'
OLD='8ec2f926aa93f9fad771a82a40561cd0e7a0efd1842f49287df055b18509e488'
CUTOFF=datetime(2026,12,19,1,50,tzinfo=timezone.utc).timestamp()
LEVELS={'95':.025,'97.5':.0125,'family':.05/12}
PRIMARY='cd8_conditional'
DIAGNOSTIC='diagnostic883'


def combinations(names):
    spec=[(j,j,1.) for j in range(len(names))]
    labels=list(names)
    for a,prefix in ((.5,''),(.25,'25:'),(.75,'75:')):
        for i,j in itertools.combinations(range(len(names)),2):
            spec.append((i,j,a))
            labels.append(prefix+names[i]+'+'+names[j])
    assert len(set(labels))==len(spec)
    return labels,spec


def losses(p,y,spec):
    residual=p-y[:,None]
    matrix=residual.T@residual/len(p)
    return np.asarray([a*a*matrix[i,i]+(1-a)**2*matrix[j,j]+2*a*(1-a)*matrix[i,j]
                       for i,j,a in spec])


def fields(names,spec):
    chosen=names.index(PRIMARY)
    extra=names.index(DIAGNOSTIC)
    public=set(inputs.PUBLIC)
    secondary=set(dpt.METHODS)
    registered=set(names)-secondary
    conventional=set(model.BASE[:12]+model.BASE[14:])
    def group(members,j=chosen,omit=False,individual=False):
        rivals=[k for k,(a,b,_) in enumerate(spec) if k!=j and names[a] in members and names[b] in members
                and (not omit or j not in (a,b)) and (not individual or a==b)]
        return j,rivals
    result=dict(full=group(registered),separate=group(registered,omit=True),
                reference=group(set(model.NAMES)-{DIAGNOSTIC}),
                conventional=group(conventional),single=group(registered,individual=True),
                nonpublic=group(set(model.NAMES)),diagnostic_full=group(registered,extra),
                diagnostic_conventional=group(conventional,extra))
    if public<=registered:
        result['public']=group(public)
        result['diagnostic_public']=group(public,extra)
    if secondary<=set(names):
        result.update(expanded=group(set(names)),expanded_separate=group(set(names),omit=True),
                      diagnostic_expanded=group(set(names),extra),expanded_public=group(public|secondary))
    for j,k in enumerate(names):
        if j!=chosen:
            result[k]=(chosen,[j])
    return result


def assess(panel,labels,groups,index,sizes=(16384,65536)):
    people=len(panel)
    point=panel.mean(0)
    omitted=(panel.sum(0)-panel)/(people-1)
    records={}
    for k,(j,ids) in groups.items():
        win=ids[np.argmin(point[ids])]
        best=point[win]
        omit=omitted[:,ids].min(1)
        gain=best-point[j]
        records[k]=dict(model=labels[j],winner=labels[win],loss=point[j],rival=best,
                        rank=1+int(np.sum(point[ids]<point[j])),rivals=len(ids),gain=gain,
                        percent=100*gain/best,omissions=(100*(omit-omitted[:,j])/omit).tolist(),
                        limits={},percent_limits={})
    for size in sizes:
        plan=np.random.default_rng([866,index,size]).multinomial(people,np.full(people,1/people),size)/people
        winners={k:np.empty(size) for k in groups}
        for start in range(0,size,1024):
            chunk=slice(start,start+1024)
            scores=plan[chunk]@panel
            for k,(_,ids) in groups.items():
                winners[k][chunk]=scores[:,ids].min(1)
        for k,(j,ids) in groups.items():
            best=winners[k]
            gain=best-plan@panel[:,j]
            for field,values in (('limits',gain),('percent_limits',100*gain/best)):
                records[k][field][str(size)]={t:np.quantile(values,[q,1-q]).tolist()
                                               for t,q in LEVELS.items()}
    return records


def stable(row):
    return min(row['gain'],min(row['omissions']),*[v['family'][0] for v in row['limits'].values()])>0.


def decision(results):
    groups=('full','separate','reference')
    clear=[s for s,g in results.items() if all(stable(g[k]) for k in groups)]
    adverse=[s for s,g in results.items() if any(q['family'][1]<0 for k in groups
                                                for q in g[k]['limits'].values())]
    pairs=[inputs.SITES[i:i+2] for i in (0,2,4) if set(inputs.SITES[i:i+2])<=set(clear)]
    return dict(sites=clear,adverse=adverse,pairs=pairs,qualifies=bool(pairs) and not adverse)


def validate(primary,public,dptpin):
    inputs.authenticate('models.json',MODELS)
    check=inputs.check
    names=model.NAMES.copy()
    available={}
    for folder,pin,lock,label in [('public',public,PUBLIC,inputs.PUBLIC),('dpt',dptpin,DPT,dpt.METHODS)]:
        path=ROOT/folder/'issued.json'
        if pin=='absent':
            check(not path.exists() or json.loads(path.read_text())['completed']>=CUTOFF,'Eligible release omitted')
            check(time.time()>=CUTOFF or 'Traceback' in (ROOT/(folder+'.log')).read_text(),'No failure')
            continue
        note=inputs.read(path,pin)
        inputs.authenticate(folder+'.json',lock)
        if folder=='public':
            check(note['recovery']==RECOVERY,'Changed recovery')
            inputs.authenticate('resume.json',RECOVERY)
        check(note['methods']==label and note['lock']==lock and note['completed']<CUTOFF,
              'Incomplete, late or changed public model')
        check(set(note['files'])=={s+'.npz' for s in inputs.SITES},'Missing public site')
        names.extend(label)
        available[folder]=note
    saves={}
    for site,modelpin in zip(inputs.SITES,primary,strict=True):
        info=inputs.read(ROOT/'models'/(site+'.json'),modelpin)
        check(info['methods']==model.NAMES and info['lock']==MODELS and info['site']==site,'Changed method')
        x,y,q,ids,ends,old,ref=inputs.cohort(site)
        file=site+'.npz'
        with np.load(inputs.checked(ROOT/'models'/file,info['file'])) as f:
            np.testing.assert_array_equal(f['reference_ids'],ref)
            np.testing.assert_array_equal(f['ids'],ids)
            np.testing.assert_array_equal(f['ends'],ends)
            np.testing.assert_allclose(f['pred'][:,-1],old,atol=2.e-13,rtol=0.)
            # Reconstruct the training errors from each block's held estimates.
            for j,fold in enumerate(f['folds']):
                test=y[:,j*32:(j+1)*32]
                residual=fold.copy()
                residual[:,:len(model.BASE)]-=np.concatenate([inputs.ranks(t) for t in test])[:,None]
                np.testing.assert_allclose(residual.T@residual/len(residual),f['products'][j],
                                           atol=2.e-13,rtol=0.)
            assert all(v['upper']-v['lower']<1.e-7 for v in info['checks'].values())
            estimates=[f['pred']]
        for folder,note in available.items():
            with np.load(inputs.checked(ROOT/folder/file,note['files'][file])) as f:
                np.testing.assert_array_equal(f['ids'],ids)
                np.testing.assert_array_equal(f['ends'],ends)
                estimates.append(f['pred'])
        pred=np.column_stack(estimates)
        check(pred.shape==(len(ids),len(names)) and np.isfinite(pred).all(),'Incomplete bank')
        for p in np.split(pred,ends[:-1]):
            n=len(p)
            check(abs(p.mean(0)-.5).max()<2.e-12,'Uncentered forecast')
            check((np.sort(p,axis=0).cumsum(0)-(np.arange(1,n+1)**2/(2*n))[:,None]).min()>-2.e-10,
                  'Infeasible ranks')
        saves[site]=pred,ends,q
    check(sum(len(p[0]) for p in saves.values())==107323,'Wrong query count')
    return names,saves


def score(lock,public,dptpin,primary):
    inputs.authenticate('scorer.json',lock)
    names,banks=validate(primary,public,dptpin)
    labels,spec=combinations(names)
    candidates=fields(names,spec)
    # First query CD4 access in this study occurs only below, once every
    # estimate for every retained competitor and laboratory has been checked.
    reader=prior.load_module(prior.BANK/'read_targets.py',prior.READER).read_targets
    sites=inputs.manifest()
    with gzip.open(inputs.checked(inputs.PREV/'comparisons.json.gz',OLD)) as f:
        baseline=json.load(f)['sites']
    directory=ROOT/'scores'
    directory.mkdir()
    details={}
    bound={}
    for index,(site,people) in enumerate(sites.items()):
        inputs.guard(1_500_000_000)
        p,ends,q=banks[site]
        rows=[]
        for key,z,v in zip(people,np.split(p,ends[:-1]),q,strict=True):
            raw=reader(site,key)
            np.testing.assert_array_equal(raw[:,1],v[:,5])
            rows.append(losses(z,inputs.ranks(raw[:,0]),spec))
        panel=np.stack(rows)
        old=baseline[site]['CD8']['comparisons']['unchanged']['loss']
        inputs.check(abs(panel[:,names.index(DIAGNOSTIC)].mean()-old)<2.e-14,'Diagnostic changed')
        dest=directory/(site+'.npy')
        with dest.open('xb') as f:
            np.save(f,panel)
        bound[site]=inputs.sha(dest)
        details[site]=assess(panel,labels,candidates,index)
        print('Scored',site,details[site]['full']['winner'],details[site]['full']['percent'],flush=True)
    record=dict(study=889,lock=lock,public=public,dpt=dptpin,primary=primary,methods=names,
                labels=labels,competitions=candidates,files=bound,sites=details,decision=decision(details))
    with (directory/'summary.csv').open('x') as out:
        writer=csv.writer(out,lineterminator='\n')
        writer.writerow(['site','contrast','candidate','winner','rank','count','mse','rival_mse',
                         'gain_pct','minimum_omission_pct','draws','low_family','high_family'])
        for site,rows in details.items():
            for k,r in rows.items():
                for size,levels in r['percent_limits'].items():
                    writer.writerow([site,k,r['model'],r['winner'],r['rank'],r['rivals'],r['loss'],r['rival'],
                                     r['percent'],min(r['omissions']),size,*levels['family']])
    path=directory/'comparisons.json.gz'
    with path.open('xb') as out:
        out.write(gzip.compress(json.dumps(record,allow_nan=False).encode(),mtime=0))
    return inputs.sha(path)


if __name__=='__main__':
    print('Saved scores',score(*sys.argv[1:4],sys.argv[4:]),flush=True)
