"""1059. Replay marker regressions with a full matrix and independently rescan the field."""
import csv
from pathlib import Path
import sys
import numpy as np
from scripts import protein1059_score as score
from scripts.protein1059_score import prior,fit
from scripts import systems_protein_shared_rank_verify as raw

LOCK = '7719b005470bf8191fd450e211a2ef6869f2f335ef724098f58c1065c337431b'


def regress(stats,k):
    """Solve the joint 126-dimensional normal equations, without elimination."""
    v = np.mean([s/s[:,0,0].sum() for s in stats],axis=0)
    penalty = np.array([.002]*3+[.01]*15)*{6:5.,7:.2}.get(k,1.)
    matrix = np.diag(np.r_[penalty,np.tile(2.*penalty,6)])
    rhs = np.zeros(126)
    for j in range(6):
        sl = slice(18*(j+1),18*(j+2))
        use = [slice(None,18),sl]
        if k==4:
            use.pop()
        if k==5:
            use.pop(0)
        for a in use:
            rhs[a] += v[j,1:,0]
            for b in use:
                matrix[a,b] += v[j,1:,1:]
    coef = np.linalg.solve(matrix,rhs)
    return coef[18:].reshape(6,18)+coef[:18]


def single(a,b,p,j,k):
    def rms(x,axis):
        return np.sqrt(np.mean(np.square(x),axis=axis))
    full = p[1] if k==8 else (p[0]+p[1]+p[2])/3
    original = p[5] if k==8 else (p[3]+p[5]+p[6])/3
    update = full[:,j]-original[:,j]
    signal = np.column_stack([full[:,j]-a[:,j],full[:,j]-b[:,j],update])
    if k==3:
        signal[:,2] = 0.
    peers = [i for i in range(6) if i!=j]
    context = [4*(a[:,j]-.5),6*rms(a[:,peers]-.5,1)-1,16*rms((full-a)[:,peers],1)-1,
               32*rms(p[:3,:,j]-p[:3,:,j].mean(0),0)-1,
               np.full(len(a),np.log(max(1.e-12,rms(update,0))/.02))]
    columns = [signal]
    for i,c in enumerate(context):
        if k==2 or (k==1 and i in (1,2)):
            c = np.zeros_like(c)
        if k==9:
            c = c[np.arange(len(c))-1]
        columns.append(signal*np.clip(c[:,None],-2,2))
    x = np.column_stack(columns)
    return x-x.mean(0)


def calibrations(root,sites,proof):
    reader = fit.bank.base.reader()
    gaps = {}
    for i in range(3):
        pair,allowed,_,blocks = fit.profiles(sites,i)
        assert proof['folds'][i]==dict(pair=pair,allowed=allowed)
        name = f'fit{i}.npz'
        with np.load(prior.checked(root/name,proof['files'][name])) as f:
            stats,weights = f['stats'],f['weights']
        # Reconstruct the sufficient statistics separately for each receiving split.
        replay = np.zeros_like(stats)
        for s,site in enumerate(allowed):
            for person,a,b,p in blocks(site):
                y = fit.bank.base.targets(reader,allowed,site,person)-a
                for j in range(6):
                    for k in range(10):
                        r = np.column_stack([y[:,j],single(a,b,p,j,k)])
                        replay[k,s,j] += (r.T@r)/(len(sites[site])*y.size)
        raw.near(replay,stats)
        w = np.stack([regress(v,k) for k,v in enumerate(replay)])
        raw.near(w,weights)
        for site in pair:
            forecasts = []
            for key,a,b,p in blocks(site):
                out = []
                for k,coef in enumerate(w):
                    shift = np.column_stack([single(a,b,p,j,k)@coef[j] for j in range(6)])
                    out.append(fit.old.net.twin.project(a+shift))
                forecasts.append(np.stack(out))
            _,saved = score.forecasts(root,site,sites,proof)
            gap = float(np.max(abs(np.concatenate(forecasts,1)-saved)))
            assert gap<2.e-11
            gaps[site] = gap
            print('Forecast',site,gap,flush=True)
    return gaps


def verify_site(index,panel,labels,new,added,stress,rows,rescan):
    n = len(panel)
    weights = {k:np.random.default_rng([866,index,k]).multinomial(n,[1/n]*n,k)/n for k in [16384,65536]}
    allowed = set(prior.PUBLIC+prior.CONVENTIONAL)
    public = [j for j,k in enumerate(labels) if set(k.split(':')[-1].split('+'))<=allowed]
    assert len(public)==590 and len(rows)==27
    def pool(x,names):
        return raw.pool(x,names,weights,rescan)
    old = pool(panel,labels)
    controls = pool(new[:,1:],added[1:])
    full = np.r_[old[0],controls[0]]
    comparisons = dict(previous=old,controls=controls,
                       full=(full,(labels+added[1:])[full.argmin()],np.minimum(old[2],controls[2]),
                             {k:np.minimum(old[3][k],controls[3][k]) for k in weights}),
                       public=pool(panel[:,public],[labels[j] for j in public]),
                       historical=(np.full(236215,stress['best']),stress['winner'],
                                   np.array(stress['omitted']),stress['draws']))
    for k in ('coalitions1031','orderflow991','rehearse1048'):
        comparisons[k] = pool(panel[:,[labels.index(k)]],[k])
    for j,k in enumerate(added[1:10],1):
        comparisons[k] = pool(new[:,[j]],[k])
    for key,value in comparisons.items():
        assert (rows[key]['rank'] is None)==(key=='historical')
        raw.review(new[:,0],rows[key],value,weights)
    for j,k in enumerate(added[:10]):
        raw.review(new[:,j],rows['previous/'+k],old,weights)


def decision(sites):
    def ok(s,k):
        r = sites[s][k]
        return min(r['gain'],min(r['omissions']),*[v['97.5'][0] for v in r['absolute'].values()])>0
    rivals = ['full','previous']
    bad = [s for s,g in sites.items() if min(v['97.5'][1] for k in rivals for v in g[k]['absolute'].values())<0]
    def passing(tests):
        wins = [s for s in sites if all(ok(s,k) for k in tests)]
        pairs = [prior.SITES[i:i+2] for i in range(0,6,2) if set(prior.SITES[i:i+2])<=set(wins)]
        return dict(sites=wins,adverse=bad,pairs=pairs,qualifies=bool(pairs) and not bad)
    ablations = ['context1059/'+s for s in ['self','basic','no_update','shuffled']]
    return dict(**passing(rivals),attribution=passing(rivals+ablations))


def verify(root,issued,summary):
    sites,proof,banks,stress = score.authenticate(root,issued,LOCK)
    dest = root/'scores'
    record = score.old.old.old.load_record(dest/'summary.json.gz',summary)
    assert record['issue']==issued and record['assessment']==LOCK and record['parent']==score.SCORED
    labels = raw.names(banks[0]['methods'])
    for item in banks[1:]:
        assert raw.names(item['methods'][:10],True)==item['methods']
        labels.extend(item['methods'])
    added = raw.names(fit.NAMES,True)
    assert len(set(labels))==len(labels)==220314 and len(set(added))==118 and record['methods']==added
    assert list(record['sites'])==list(sites)==prior.SITES
    with (dest/'comparisons.csv').open() as f:
        rows = list(csv.DictReader(f))
        assert len(rows)==324 and rows==[{k:'' if v is None else str(v) for k,v in row.items()}
                                        for row in score.table(record['sites'])]
    answer = prior.load_module(prior.BANK/'read_targets.py',prior.READER).read_targets
    rescan = prior.load_module(score.screen.old.source.old.ROOT/'fast.py',prior.FAST).rescan
    checks = {}
    for idx,(site,people) in enumerate(sites.items()):
        panel = score.past(site,banks)
        name = site+'.npz'
        with np.load(prior.checked(dest/name,record['files'][name])) as f:
            saved = f['losses']
        ends,pred = score.forecasts(root,site,sites,proof)
        literal = np.stack([raw.losses(q,answer(site,k)) for q,k in
                            zip(np.split(pred,ends[:-1],axis=1),people,strict=True)])
        raw.near(saved,literal)
        verify_site(idx,panel,labels,saved,added,stress[site],record['sites'][site],rescan)
        checks[site] = dict(loss_gap=float(abs(saved-literal).max()),people=len(people),comparisons=27)
        print(site,checks[site],flush=True)
    assert decision(record['sites'])==record['decision']
    return prior.write(root/'verification.json',dict(study=1059,sites=checks,issue=issued,
                       score=summary,comparison_sha256=prior.digest(dest/'comparisons.csv'),decision=record['decision']))


if __name__=='__main__':
    root,issued = Path(sys.argv[1]),sys.argv[2]
    if len(sys.argv)==3:
        proof = prior.read(prior.checked(root/'issued.json',issued))
        fit.old.net.frozen(root,'issue',score.LOCK)
        gaps = calibrations(root,fit.bank.source.site_map(),proof)
        print(prior.write(root/'replay.json',dict(issue=issued,gaps=gaps)))
    else:
        print(verify(root,issued,sys.argv[3]))
