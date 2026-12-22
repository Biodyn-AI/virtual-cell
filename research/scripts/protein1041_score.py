"""1041. Include the two frozen historical banks and all new control pairs."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scripts import protein1041_issue as issue
from scripts import systems_protein_shared_rank_score as screen
from scripts import five_expected_rank_run as prior

LOCK = 'df4ec3c68b7d6a23c7b69a4e91da44e396807b6cab0dd12a29eb0d289c90e1ed'
PREVIOUS = prior.BASE/'1031-scoring-restart/scores'
EXTRA = prior.BASE/'2026-12-21-systems-protein-shared-rank'
BEFORE = '7b07679cbe194b05d1c6523d054fe7c25d9eb9c0467b7a7e7fcaaee2c4667189'
SHARED = 'ecc84ed1abe833d554c9ce5c9c108d6157cf55ff3c4b1c9b1430e480500d6a33'
DIRECT = ('direct_vs_separate','direct_vs_unit')
ATTRIBUTION = ('full','previous',*[issue.NAMES[i] for i in (1,2,4,5,6)],*DIRECT)


def evaluate(panel,labels,public,new,methods,index,stress,sampled,sizes=screen.old.ceiling.DRAWS):
    rows = screen.evaluate(panel,labels,public,new,methods,index,stress,sampled,sizes)
    # Study 1037 used its first two controls as a separate head-to-head test.
    # Here they are both controls for the nominee and have no such comparison.
    rows.pop(screen.DIRECT)
    counts = {n:screen.old.ceiling.counts(len(panel),index,n) for n in sizes}
    rows['shared1037'] = screen.old.base.fixed(new[:,0],panel[:,labels.index('shared1037')],'shared1037',counts)
    for k,j in zip(DIRECT,(8,9),strict=True):
        rows[k] = screen.old.base.fixed(new[:,7],new[:,j],methods[j],counts)
    return rows


def decision(sites):
    def verdict(keys):
        wins,adverse = [],[]
        for site,rows in sites.items():
            tests = [rows[k] for k in keys]
            limits = [v['97.5'] for r in tests for v in r['absolute'].values()]
            if min(a for a,b in limits)>0 and all(r['gain']>0 and min(r['omissions'])>0 for r in tests):
                wins.append(site)
            if min(b for a,b in limits)<0:
                adverse.append(site)
        pairs = [p for p in screen.old.base.PAIRS if set(p)<=set(wins)]
        return dict(sites=wins,adverse=adverse,pairs=pairs,qualifies=bool(pairs) and not adverse)
    return dict(**verdict(('full','previous')),attribution=verdict(ATTRIBUTION))


def load_record(path,pin):
    return json.loads(gzip.decompress(prior.checked(path,pin).read_bytes()))


def authenticate(root,issued,assessment):
    issue.frozen(root,LOCK)
    for line in prior.checked(root/'score.sha256',assessment).read_text().splitlines():
        h,name = line.split('  ')
        prior.checked(root/'repo'/name,h)
        prior.checked(prior.REPO/name,h)
    shared = load_record(EXTRA/'scores/summary.json.gz',SHARED)
    sites,_,previous,stress = screen.authenticate(EXTRA,PREVIOUS,BEFORE,shared['issue'],
                                                  shared['lock'],shared['assessment'])
    prior.checked(prior.REPO/'results/systems_protein_shared_rank_scores.json.gz',SHARED)
    prior.checked(prior.REPO/'results/protein1041_issued.json',issued)
    receipt = prior.read(prior.checked(root/'issued.json',issued))
    prior.check(receipt['study']==1041 and receipt['plan']==issue.net.PLAN and receipt['net']==issue.LOCK and
                receipt['lock']==LOCK and receipt['prior']==prior.MANIFEST and receipt['sites']==list(sites)
                and receipt['names']==issue.NAMES,'Issue')
    pred = {}
    for i,(pair,pin) in enumerate(zip(screen.old.base.PAIRS,receipt['pairs'],strict=True)):
        source = root/str(i)
        proof = prior.read(prior.checked(source/'issued.json',pin))
        prior.check(proof['pair']==list(pair) and set(proof['allowed'])==set(sites)-set(pair) and
                    proof['profiles']==receipt['profiles'] and proof['parent']==issue.bank.CENTER and
                    proof['lock']==LOCK and proof['names']==issue.NAMES,'Pair excluded')
        for site in pair:
            name = site+'.npz'
            with np.load(prior.checked(source/name,proof['files'][name])) as f, \
                 np.load(prior.checked(EXTRA/name,prior.read(EXTRA/'issued.json')['files'][name])) as earlier:
                screen.validate(f,earlier,len(sites[site]))
                pred[site] = f['ends'],f['pred']
    return sites,pred,previous,shared,stress


def past(site,previous,shared):
    name = site+'.npy'
    first = np.load(prior.checked(PREVIOUS/name,previous['files'][name]))
    second = np.load(prior.checked(EXTRA/'scores'/name,shared['files'][name]))
    prior.check(first.shape[1]==219842 and second.shape==(len(first),118),'Prior fields')
    return np.column_stack([first,second])


def table(sites):
    for site,comparisons in sites.items():
        for key,row in comparisons.items():
            for n in row['absolute']:
                line = dict(site=site,comparison=key,draws=n)
                line.update({k:row[k] for k in ('loss','rival','gain','percent','winner','rank','rivals')})
                line['worst_omission_pct'] = min(row['omissions'])
                for field in ('absolute','intervals'):
                    for level,limits in row[field][n].items():
                        line[f'lower_{field}_{level}'],line[f'upper_{field}_{level}'] = limits
                yield line


def score(root,issued,assessment):
    sites,pred,previous,shared,stress = authenticate(root,issued,assessment)
    labels,_,groups = screen.old.fields(previous['methods'])
    labels = labels+shared['methods']
    prior.check(len(set(labels))==len(labels)==219960 and len(groups['public'])==590,'Old roster')
    sampled = prior.load_module(screen.old.source.old.ROOT/'fast.py',prior.FAST).sampled
    dest = root/'scores'
    dest.mkdir()
    reader = screen.old.base.reader()
    reports,files = {},{}
    for i,(site,people) in enumerate(sites.items()):
        panel = past(site,previous,shared)
        ends,forecasts = pred[site]
        blocks = np.split(forecasts,ends[:-1],axis=1)
        new = np.empty((len(people),118))
        for j,(key,block) in enumerate(zip(people,blocks,strict=True)):
            y = screen.old.base.targets(reader,prior.SITES,site,key)
            methods,new[j] = screen.losses(block,y,issue.NAMES)
        prior.check(np.isfinite(new).all(),'New losses')
        path = dest/(site+'.npy')
        with path.open('xb') as f:
            np.save(f,new)
        files[path.name] = prior.digest(path)
        row = evaluate(panel,labels,groups['public'],new,methods,i,stress[site],sampled)
        reports[site] = row
        print(site,{k:round(row[k]['percent'],6) for k in ('full','public','orderflow991',*DIRECT)},flush=True)
    record = dict(study=1041,plan=issue.net.PLAN,issue=issued,previous=BEFORE,shared=SHARED,
                  assessment=assessment,methods=methods,files=files,sites=reports,
                  decision=decision(reports),screen_only=True)
    path = dest/'summary.json.gz'
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(record,allow_nan=False).encode(),mtime=0))
    rows = list(table(reports))
    prior.check(len(rows)==348,'Incomplete table')
    with (dest/'comparisons.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(prior.digest(path),flush=True)


if __name__=='__main__':
    score(Path(sys.argv[1]),*sys.argv[2:])
