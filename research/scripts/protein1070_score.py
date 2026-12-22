"""1070. Evaluate the held-pair graph forecasts and all control pairs."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scripts import protein1070_issue as fit
from scripts import protein1059_score as old
from scripts.protein1059_score import prior,screen,table
from scripts.protein1041_score import load_record

LOCK = '96d1337f2d93bdfe85dbc8ebd0ec4587ea9e8d650f4f66de24e1f078f0d046b5'
SCORED = '56f6aa475d6cc38810a7961601be755b0c12d63c7f536c07285c8816f474f333'
TESTS = ['full','previous',*[fit.NAMES[k] for k in (1,2,3,9)]]


def verdict(sites):
    def passes(record):
        return min(record['gain'],min(record['omissions']),
                   *[ci['97.5'][0] for ci in record['absolute'].values()])>0
    adverse = [s for s,g in sites.items() if any(ci['97.5'][1]<0 for k in TESTS[:2]
                                                 for ci in g[k]['absolute'].values())]
    def passing(keys):
        wins = [s for s,g in sites.items() if all(passes(g[k]) for k in keys)]
        pairs = [p for p in screen.old.base.PAIRS if set(p)<=set(wins)]
        return dict(sites=wins,adverse=adverse,pairs=pairs,qualifies=bool(pairs) and not adverse)
    return dict(**passing(TESTS[:2]),attribution=passing(TESTS))


def authenticate(root,pin,lock):
    if not __debug__:
        raise ValueError('Require assertions')
    fit.old.net.frozen(root,'issue',LOCK)
    fit.old.net.frozen(root,'score',lock)
    previous = load_record(fit.ROOT/'scores/summary.json.gz',SCORED)
    prior.checked(prior.REPO/'results/protein1059_scores.json.gz',SCORED)
    sites,receipt,banks,stress = old.authenticate(fit.ROOT,fit.PARENT,previous['assessment'])
    assert previous['study']==1059 and previous['issue']==fit.PARENT and previous['plan']==receipt['plan']
    assert previous['parent']==old.SCORED and previous['methods'][:10]==receipt['names']
    prior.checked(prior.REPO/'results/protein1070_issued.json',pin)
    proof = prior.read(prior.checked(root/'issued.json',pin))
    assert proof['plan']==fit.PLAN and proof['parent']==fit.PARENT and proof['lock']==LOCK
    assert proof['study']==1070 and proof['names']==fit.NAMES and len(proof['folds'])==3
    for fold,pair in zip(proof['folds'],screen.old.base.PAIRS,strict=True):
        assert fold['pair']==list(pair) and set(fold['allowed'])==set(sites)-set(pair)
    assert proof['folds']==receipt['folds']
    return sites,proof,(*banks,previous),stress


def past(site,banks):
    name = site+'.npz'
    with np.load(prior.checked(fit.ROOT/'scores'/name,banks[-1]['files'][name])) as f:
        return np.column_stack([old.past(site,banks[:-1]),f['losses']])


def forecasts(root,site,sites,proof):
    name = site+'.npz'
    with np.load(prior.checked(root/name,proof['files'][name])) as f, np.load(old.fit.ROOT/'profiles'/name) as ref:
        screen.validate(f,ref,len(sites[site]))
        return f['ends'],f['pred']


def score(root,pin,lock):
    sites,proof,banks,stress = authenticate(root,pin,lock)
    labels,_,groups = screen.old.fields(banks[0]['methods'])
    for item in banks[1:]:
        labels.extend(item['methods'])
    assert len(set(labels))==len(labels)==220432 and len(groups['public'])==590
    sampled = prior.load_module(screen.old.source.old.ROOT/'fast.py',prior.FAST).sampled
    dest = root/'scores'
    dest.mkdir()
    reader = screen.old.base.reader()
    reports,files = {},{}
    for i,(site,people) in enumerate(sites.items()):
        panel = past(site,banks)
        ends,pred = forecasts(root,site,sites,proof)
        rows = np.empty((len(people),118))
        for j,(key,block) in enumerate(zip(people,np.split(pred,ends[:-1],axis=1),strict=True)):
            y = screen.old.base.targets(reader,prior.SITES,site,key)
            methods,rows[j] = screen.losses(block,y,fit.NAMES)
        assert np.isfinite(rows).all()
        name = site+'.npz'
        files[name] = fit.bank.save(dest/name,losses=rows)
        stats = screen.evaluate(panel,labels,groups['public'],rows,methods,i,stress[site],sampled)
        stats.pop(screen.DIRECT)
        counts = {n:screen.old.ceiling.counts(len(people),i,n) for n in screen.old.ceiling.DRAWS}
        name = 'context1059'
        stats[name] = screen.old.base.fixed(rows[:,0],panel[:,labels.index(name)],name,counts)
        reports[site] = stats
        print(site,{k:round(stats[k]['percent'],6) for k in ['full','public',name,*TESTS[2:]]},flush=True)
    record = dict(study=1070,plan=proof['plan'],issue=pin,parent=SCORED,
                  assessment=lock,methods=methods,files=files,sites=reports,decision=verdict(reports))
    path = dest/'summary.json.gz'
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(record,allow_nan=False).encode(),mtime=0))
    rows = list(table(reports))
    assert len(rows)==6*27*2
    with (dest/'comparisons.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(prior.digest(path),flush=True)


if __name__=='__main__':
    score(Path(sys.argv[1]),*sys.argv[2:])
