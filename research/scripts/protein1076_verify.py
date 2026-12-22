"""Rebuild regression, held predictions, tied losses and paired comparisons. Then pool forecasts."""
import csv
from pathlib import Path
import sys
import numpy as np
from scripts import protein1076_score as score
from scripts.protein1076_score import prior,pool,m,FIXED,DRAWS
from scripts import systems_protein_shared_rank_verify as raw
from scripts import protein1070_replay as replay
from scripts.protein1076_counts import MARKERS

LOCK = '126c267b32e944bfe190f638b811aa780ea661ae877171dd25b6e098c0941efe'
POOL = '7b7ea7bb968ac11dbf526651156212570e45772fe3ccb917cfe0dcea9156c3b2'
METHODS = ['partial1076']+['partial1076/'+k for k in ('old','cite','displaced','unadapted','no_graph',
                                                        'direct','direct_old','direct_cite','direct_displaced')]


def graph(a,b,p,q,direct):
    kernel = replay.graph(np.c_[raw.ranks(q)*.5,a])
    adapted = (p[0]+p[1]+p[2])/3.
    orig = (p[3]+p[5]+p[6])/3.
    cols = [adapted-a,adapted-b,adapted-orig]
    change = list(direct-adapted)
    h = np.column_stack([*cols,a,a*a,*change])
    extras = [[v] for v in change]
    for i in range(1,13):
        h = (h+kernel@h)/2.
        if i in (1,4,12):
            u,v,w,r,s,*new = np.split(h,10,axis=1)
            cols.extend([u,v,w,r-a,s-r**2])
            if i<12:
                for values,delta in zip(extras,new,strict=True):
                    values.append(delta)
    fields = [np.stack([*cols,*extra],axis=2) for extra in extras]
    fields.append(fields[0]*np.isin(np.arange(21),[0,1,2,18]))
    return [x-x.mean(0) for x in fields]


def regress(stats):
    v = np.mean([s/s[:,0,0].sum() for s in stats],axis=0)
    penalty = np.where(np.isin(np.arange(21),[0,1,2,18]),.002,.01)
    matrix = np.diag(np.r_[penalty,np.tile(2.*penalty,6)])
    rhs = np.zeros(147)
    for j in range(6):
        idx = [slice(None,21),slice(21*(j+1),21*(j+2))]
        for a in idx:
            rhs[a] += v[j,1:,0]
            for b in idx:
                matrix[a,b] += v[j,1:,1:]
    coef = np.linalg.solve(matrix,rhs)
    return coef[21:].reshape(6,21)+coef[:21]


def calibrations(root,sites,proof):
    answer = score.base.reader()
    gaps = {}
    for i in range(3):
        pair,allowed,_,blocks = m.graph.base.profiles(sites,i)
        assert proof['folds'][i]==dict(pair=pair,allowed=allowed)
        name = f'fit{i}.npz'
        with np.load(m.checked(root/name,proof['files'][name])) as f:
            stats,weights = f['stats'],f['weights']
        moments = np.zeros_like(stats)
        for j,site in enumerate([*allowed,*pair]):
            name = site+'.npz'
            with np.load(m.checked(root/'profiles'/name,proof['profiles'][name])) as f:
                ends,direct,visible = f['ends'],f['seeds'].sum(0)/2.,f['q']
            predictions = []
            lo = 0
            for (key,a,b,p),hi in zip(blocks(site),ends,strict=True):
                z = direct[:,lo:hi]
                x = graph(a,b,p,visible[lo:hi],z)
                if site in allowed:
                    y = raw.ranks(answer(site,key))-a
                    for k,u in enumerate(x):
                        for t in range(6):
                            matrix = np.c_[y[:,t],u[:,t]]
                            moments[k,j,t] += matrix.T@matrix/(len(sites[site])*y.size)
                else:
                    adjusted = [m.net.twin.project(a+(u*w).sum(2)) for u,w in zip(x,coef,strict=True)]
                    predictions.append(np.stack([*adjusted,*z[:4]]))
                lo = hi
            if j==3:
                raw.near(moments,stats)
                coef = np.stack([regress(g) for g in moments])
                raw.near(coef,weights)
            if site in pair:
                with np.load(m.checked(root/name,proof['files'][name])) as f:
                    gap = float(abs(f['pred']-np.concatenate(predictions,axis=1)).max())
                assert gap<2.e-11
                gaps[site] = gap
                print('Regression',site,gap,flush=True)
    return gaps


def verify_rows(idx,saved,old,rows):
    n = len(saved)
    weights = {k:np.random.default_rng([866,idx,k]).multinomial(n,[1/n]*n,k)/n for k in DRAWS}
    def exact(x,labels):
        points = x.mean(0)
        return (points,labels[points.argmin()],np.array([np.delete(x,j,0).mean(0).min() for j in range(n)]),
                {k:(w@x).min(1) for k,w in weights.items()})
    previous = score.stored(old,'previous')
    added = raw.names(METHODS,True)
    controls = exact(saved[:,1:],added[1:])
    all_points = np.r_[previous[0],controls[0]]
    first = previous[1] if all_points.argmin()<220550 else controls[1]
    full = all_points,first,np.minimum(previous[2],controls[2]),{k:np.minimum(previous[3][k],controls[3][k]) for k in weights}
    comparisons = dict(previous=previous,controls=controls,full=full,public=score.stored(old,'public'),
                       historical=(np.full(236215,old['stress_best']),str(old['stress_winner']),
                                   old['stress_omit'],{k:old[f'stress_draw{k}'] for k in weights}))
    for j,k in enumerate(FIXED):
        comparisons[k] = exact(old['fixed'][:,[j]],[k])
    for j,k in enumerate(METHODS[1:],1):
        comparisons[k] = exact(saved[:,[j]],[k])
    for key,summary in comparisons.items():
        assert (rows[key]['rank'] is None)==(key=='historical')
        raw.review(saved[:,0],rows[key],summary,weights)
    for j,k in enumerate(METHODS):
        raw.review(saved[:,j],rows['previous/'+k],previous,weights)
    for j,key in enumerate(('direct_vs_old','direct_vs_cite','direct_vs_displaced'),7):
        raw.review(saved[:,6],rows[key],comparisons[METHODS[j]],weights)
    assert len(rows)==32


def decision(sites):
    def passes(s,k):
        r = sites[s][k]
        return min(r['gain'],min(r['omissions']),*[v['97.5'][0] for v in r['absolute'].values()])>0
    rivals = ['full','previous']
    bad = [s for s,g in sites.items() if min(v['97.5'][1] for k in rivals for v in g[k]['absolute'].values())<0]
    def passing(tests):
        wins = [s for s in sites if all(passes(s,k) for k in tests)]
        pairs = [prior.SITES[i:i+2] for i in range(0,6,2) if set(prior.SITES[i:i+2])<=set(wins)]
        return dict(sites=wins,adverse=bad,pairs=pairs,qualifies=bool(pairs) and not bad)
    ablations = METHODS[1:4]+['direct_vs_old','direct_vs_cite','direct_vs_displaced']
    return dict(**passing(rivals),attribution=passing(rivals+ablations))


def gain(x,y,a,b):
    g,h = 100.*(a-x)/a,100.*(b-y)/b
    return dict(loss=x[0],reference=a[0],percent=g[0],person_omissions=g[1:141].tolist(),
                site_omissions=g[141:147].tolist(),pair_omissions=g[147:150].tolist(),
                person_interval=np.quantile(g[150:],[.0125,.9875]).tolist(),
                cohort_interval=np.quantile(h,[.0125,.9875]).tolist())


def secondary(root,blocks,markers,points):
    earlier = root.parent/'2026-12-21-protein-1073'
    info = m.read(m.checked(earlier/'summary.json',POOL))
    weights,exact = pool.weights([len(x) for x in blocks])
    def estimates(arrays):
        return weights@np.vstack(arrays),exact@np.stack([b.mean(0) for b in arrays])
    x,y = estimates(blocks)
    with np.load(m.checked(earlier/'replicates.npz',info['replicates'])) as f:
        previous = np.minimum(f['shared'],f['nominee'])
        cohorts = np.minimum(f['cohort_shared'],f['cohort_nominee'])
        full = np.minimum(previous,x[:,1:].min(1))
        total = np.minimum(cohorts,y[:,1:].min(1))
        groups = dict(full=gain(x[:,0],y[:,0],full,total),previous=gain(x[:,0],y[:,0],previous,cohorts),
                      public=gain(x[:,0],y[:,0],f['public'],f['cohort_public']),
                      graph1070=gain(x[:,0],y[:,0],f['nominee'],f['cohort_nominee']))
    for j,key in enumerate(METHODS[1:4],1):
        groups[key] = gain(x[:,0],y[:,0],x[:,j],y[:,j])
        groups[score.DIRECT[j-1]] = gain(x[:,6],y[:,6],x[:,6+j],y[:,6+j])
    for j,name in enumerate(MARKERS[5:]):
        z,t = estimates([r[:,:,j] for r in markers])
        for i,k in ((0,'calibrated'),(2,'direct')):
            groups[k+'/'+name] = gain(z[:,i],t[:,i],z[:,i+1],t[:,i+1])
    rivals = np.column_stack([points,np.stack([b[:,1:].mean(0) for b in blocks])])
    a = np.array([b[:,0].mean() for b in blocks])[:,None]
    raw.near(rivals.mean(0).min(),full[0])
    raw.near(a.mean(),x[0,0])
    return dict(study=1076,previous=POOL,rank=1+int(sum(rivals.mean(0)<a.mean())),rivals=rivals.shape[1],
                beats_everywhere=int(np.all(a<rivals,0).sum()),loses_everywhere=int(np.all(a>rivals,0).sum()),
                comparisons=groups)


def verify(root,pin):
    sites,proof,info = score.authenticate(root,LOCK)
    dest = root/'scores'
    record = pool.load_record(dest/'summary.json.gz',pin)
    assert record['study']==1076 and record['plan']==proof['plan']==m.PLAN
    assert record['field']==score.FIELD and record['parent']==pool.SOURCE
    assert record['issue']==score.ISSUE and record['assessment']==LOCK
    assert record['methods']==raw.names(METHODS,True) and proof['names']==METHODS
    assert list(record['sites'])==list(sites)==prior.SITES
    with (dest/'comparisons.csv').open() as f:
        rows = list(csv.DictReader(f))
        assert len(rows)==384 and rows==[{k:'' if v is None else str(v) for k,v in row.items()}
                                        for row in score.table(record['sites'])]
    answer = prior.load_module(prior.BANK/'read_targets.py',prior.READER).read_targets
    checks,blocks,markers,points = {},[],[],[]
    for idx,(site,people) in enumerate(sites.items()):
        name = site+'.npz'
        with np.load(m.checked(root/name,proof['files'][name])) as f:
            ends,pred = f['ends'],f['pred']
        with np.load(m.checked(dest/name,record['files'][name])) as f:
            saved = f['losses']
        losses,per_marker = [],[]
        for key,z in zip(people,np.split(pred,ends[:-1],axis=1),strict=True):
            target = answer(site,key)
            losses.append(raw.losses(z,target))
            per_marker.append(np.mean((z[[0,1,6,7]]-raw.ranks(target))**2,axis=1))
        literal = np.stack(losses)
        raw.near(saved,literal)
        raw.near(saved[:,[0,1,6,7]],np.mean(per_marker,axis=2))
        with np.load(m.checked(root/'field'/name,info['files'][name])) as f:
            verify_rows(idx,saved,f,record['sites'][site])
            points.append(f['previous_points'])
        checks[site] = dict(loss_gap=float(abs(saved-literal).max()),people=len(people),comparisons=32)
        blocks.append(saved)
        markers.append(np.stack(per_marker))
        print(site,checks[site],flush=True)
    assert decision(record['sites'])==record['decision']
    pooled = secondary(root,blocks,markers,np.stack(points))
    gaps = calibrations(root,sites,proof)
    secondary_pin = prior.write(root/'pooled.json',pooled)
    return prior.write(root/'verification.json',dict(study=1076,sites=checks,issue=score.ISSUE,
                       score=pin,comparison_sha256=prior.digest(dest/'comparisons.csv'),pooled=secondary_pin,
                       prediction_gaps=gaps,decision=record['decision']))


if __name__=='__main__':
    print(verify(Path(sys.argv[1]),sys.argv[2]))
