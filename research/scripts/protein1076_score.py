"""Reselect the whole historical field and all matched control mixtures."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scripts import protein1076_issue as m
from scripts.protein1076_field import FIXED,DRAWS,prior,screen,pool
from scripts.protein1041_score import table

ISSUE = '1f354a68e596777030ec055c2a45c3881d076cf930bf5b86e8a663a8d0b069a6'
LOCK = 'dacd0a974b3c17aa21adb843831a269b4bd96fff4660512e5197cfed2e81428f'
FIELD = 'f5e9409b0e1af94310f5d264327494860304fe7ef443ec8ad0d0350516a28680'
DIRECT = ('direct_vs_old','direct_vs_cite','direct_vs_displaced')
GATE = ('full','previous',*m.NAMES[1:4],*DIRECT)
base = screen.old.base


def union(a,b):
    return (np.r_[a[0],b[0]],a[1] if min(a[0])<=min(b[0]) else b[1],np.minimum(a[2],b[2]),
            {k:np.minimum(a[3][k],b[3][k]) for k in a[3]})


def decision(sites):
    def passes(record):
        return min(record['gain'],min(record['omissions']),
                   *[ci['97.5'][0] for ci in record['absolute'].values()])>0
    adverse = [s for s,g in sites.items() if any(ci['97.5'][1]<0 for k in GATE[:2]
                                                 for ci in g[k]['absolute'].values())]
    def passing(keys):
        wins = [s for s,g in sites.items() if all(passes(g[k]) for k in keys)]
        pairs = [p for p in base.PAIRS if set(p)<=set(wins)]
        return dict(sites=wins,adverse=adverse,pairs=pairs,qualifies=bool(pairs) and not adverse)
    return dict(**passing(GATE[:2]),attribution=passing(GATE))


def authenticate(root,lock):
    assert __debug__
    for key,pin in [('net',m.LOCK),('issue',LOCK),('score',lock)]:
        m.net.frozen(root,key,pin)
    proof = m.read(m.checked(root/'issued.json',ISSUE))
    m.checked(Path('results/protein1076_issued.json'),ISSUE)
    training = m.read(m.checked(root/'trained.json',proof['training']))
    counts = m.read(m.checked(root/'counts.json',training['counts']))
    m.checked(root/'acquisition.json',counts['inputs'])
    m.checked(root/'panels.npz',counts['sha256'])
    for obj in [training,proof]:
        for filename,digest in obj['files'].items():
            m.checked(root/filename,digest)
    assert proof['plan']==training['plan']==m.PLAN and proof['lock']==LOCK and training['lock']==m.LOCK
    assert proof['study']==training['study']==1076 and proof['names']==m.NAMES
    info = m.read(m.checked(root/'field/index.json',FIELD))
    assert info['parent']==pool.SOURCE and info['fixed']==list(FIXED) and info['methods']==220550
    sites = m.bank.source.site_map()
    for fold,pair in zip(proof['folds'],base.PAIRS,strict=True):
        assert fold['pair']==list(pair) and set(fold['allowed'])==set(sites)-set(pair)
    old = m.read(m.checked(m.graph.base.ROOT/'issued.json',m.graph.base.PARENT))
    previous = m.read(m.checked(m.graph.base.ROOT/'profiles/issued.json',old['profiles']))
    for site,people in sites.items():
        name = site+'.npz'
        with np.load(m.checked(root/'field'/name,info['files'][name])) as f:
            assert f['people'].tolist()==list(people)
        m.checked(root/'profiles'/name,proof['profiles'][name])
        with np.load(root/name) as f, np.load(m.checked(m.graph.base.ROOT/'profiles'/name,
                                                         previous['files'][name])) as prior_f:
            screen.validate(f,prior_f,len(people))
    return sites,proof,info


def stored(f,key):
    return (f[key+'_points'],str(f[key+'_winner']),f[key+'_omit'],{n:f[f'{key}_draw{n}'] for n in DRAWS})


def evaluate(f,losses,names,index,sampled):
    previous = stored(f,'previous')
    public = stored(f,'public')
    counts = {n:screen.old.ceiling.counts(len(losses),index,n) for n in DRAWS}
    _,omit,_,draws = screen.old.ceiling.rivals(losses[:,1:],index,sampled,DRAWS)
    means = losses[:,1:].mean(0)
    controls = means,names[1+means.argmin()],omit,draws
    def contrast(cost,summary):
        points,winner,omit,draws = summary
        return base.contrast(cost,winner,1+int(np.sum(points<cost.mean())),len(points),
                             float(points.min()),omit,draws,counts)
    y = losses[:,0]
    rows = {k:contrast(y,v) for k,v in dict(previous=previous,public=public,controls=controls,
                                            full=union(previous,controls)).items()}
    rows['historical'] = base.contrast(y,str(f['stress_winner']),None,236215,float(f['stress_best']),
                                        f['stress_omit'],{n:f[f'stress_draw{n}'] for n in DRAWS},counts)
    for j,k in enumerate(FIXED):
        rows[k] = base.fixed(y,f['fixed'][:,j],k,counts)
    for j,k in enumerate(m.NAMES):
        rows['previous/'+k] = contrast(losses[:,j],previous)
        if j:
            rows[k] = base.fixed(y,losses[:,j],k,counts)
    for j,k in enumerate(DIRECT,7):
        rows[k] = base.fixed(losses[:,6],losses[:,j],m.NAMES[j],counts)
    assert len(rows)==32
    return rows


def score(root,lock):
    sites,proof,info = authenticate(root,lock)
    sampled = prior.load_module(screen.old.source.old.ROOT/'fast.py',prior.FAST).sampled
    dest = root/'scores'
    dest.mkdir()
    reader = base.reader()
    reports,files = {},{}
    for i,(site,people) in enumerate(sites.items()):
        name = site+'.npz'
        with np.load(m.checked(root/name,proof['files'][name])) as f:
            pred,ends = f['pred'],f['ends']
        rows = np.empty((len(people),118))
        for j,(key,block) in enumerate(zip(people,np.split(pred,ends[:-1],axis=1),strict=True)):
            y = base.targets(reader,prior.SITES,site,key)
            methods,rows[j] = screen.losses(block,y,m.NAMES)
        assert np.isfinite(rows).all()
        files[name] = m.bank.save(dest/name,losses=rows)
        with np.load(m.checked(root/'field'/name,info['files'][name])) as f:
            reports[site] = evaluate(f,rows,methods,i,sampled)
        print(site,'scored',flush=True)
    record = dict(study=1076,plan=m.PLAN,issue=ISSUE,field=FIELD,parent=pool.SOURCE,
                  assessment=lock,methods=methods,files=files,sites=reports,decision=decision(reports))
    path = dest/'summary.json.gz'
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(record,allow_nan=False).encode(),mtime=0))
    rows = list(table(reports))
    assert len(rows)==6*32*2
    with (dest/'comparisons.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(prior.digest(path),flush=True)


if __name__=='__main__':
    score(Path(sys.argv[1]),sys.argv[2])
