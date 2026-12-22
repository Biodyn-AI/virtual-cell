"""1044. Compare calibrated and stand-alone count transports with frozen alternatives."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scripts import protein1044 as m
from scripts import protein1041_score as old
from scripts.protein1041_score import screen,prior,BEFORE,SHARED,table

CONDITIONAL = '74406dfe117724f7f7aff8d65e56792a2e814eeb31c9b5cc563a3daa45fac0a1'
LOCK = 'ff09b8fc41038f07c3adb1c96c142293902280c8946ea0944532ca6747ba744f'
ATTRIBUTION = ('full','previous',m.NAMES[1],m.NAMES[2],m.NAMES[6],'direct_vs_original',
               'direct_vs_median','direct_vs_uniform')


def evaluate(panel,labels,public,new,methods,index,stress,sampled,sizes=screen.old.ceiling.DRAWS):
    rows = screen.evaluate(panel,labels,public,new,methods,index,stress,sampled,sizes)
    rows.pop(screen.DIRECT)
    counts = {n:screen.old.ceiling.counts(len(panel),index,n) for n in sizes}
    fixed = screen.old.base.fixed
    for name in ('shared1037','conditional1041'):
        rows[name] = fixed(new[:,0],panel[:,labels.index(name)],name,counts)
    key = 'conditional1041/direct_joint'
    for j,k in enumerate(('direct','median','uniform'),7):
        rows[k+'_vs_original'] = fixed(new[:,j],panel[:,labels.index(key)],key,counts)
        if j>7:
            rows['direct_vs_'+k] = fixed(new[:,7],new[:,j],methods[j],counts)
    return rows


def decision(sites):
    def passes(record):
        return min(record['gain'],min(record['omissions']),
                   *[ci['97.5'][0] for ci in record['absolute'].values()])>0
    primary = ('full','previous')
    adverse = [s for s,g in sites.items() if any(ci['97.5'][1]<0 for k in primary
                                                  for ci in g[k]['absolute'].values())]
    def verdict(keys):
        wins = [s for s,g in sites.items() if all(passes(g[k]) for k in keys)]
        pairs = [p for p in screen.old.base.PAIRS if set(p)<=set(wins)]
        return dict(sites=wins,adverse=adverse,pairs=pairs,qualifies=bool(pairs) and not adverse)
    return dict(**verdict(primary),attribution=verdict(ATTRIBUTION))


def authenticate(root,issued,assessment):
    m.frozen(root,LOCK)
    for line in prior.checked(root/'score.sha256',assessment).read_text().splitlines():
        h,name = line.split('  ')
        prior.checked(root/'repo'/name,h)
        prior.checked(prior.REPO/name,h)
    cond = old.load_record(m.PARENT/'scores/summary.json.gz',CONDITIONAL)
    prior.checked(prior.REPO/'results/protein1041_scores.json.gz',CONDITIONAL)
    sites,pack,previous,shared,stress = old.authenticate(m.PARENT,m.HISTORY,cond['assessment'])
    prior.checked(prior.REPO/'results/protein1044_issued.json',issued)
    receipt = prior.read(prior.checked(root/'issued.json',issued))
    prior.check(receipt['study']==1044 and receipt['plan']==m.PLAN and receipt['lock']==LOCK
                and receipt['parent']==m.HISTORY and receipt['names']==m.NAMES
                and receipt['sites']==list(sites),'Study and roster')
    pred = {}
    for i,(pair,pin) in enumerate(zip(screen.old.base.PAIRS,receipt['pairs'],strict=True)):
        source = root/str(i)
        proof = prior.read(prior.checked(source/'issued.json',pin))
        prior.check(proof['pair']==list(pair) and set(proof['allowed'])==set(sites)-set(pair) and
                    proof['profiles']==receipt['profiles'] and proof['parent']==m.HISTORY and
                    proof['lock']==LOCK and proof['names']==m.NAMES,'Pair excluded')
        for site in pair:
            name = site+'.npz'
            with np.load(prior.checked(source/name,proof['files'][name])) as f, \
                 np.load(prior.checked(screen.old.prior.BASE/'2026-12-19-systems-protein-coalitions/profiles'/name,
                 prior.read(screen.old.prior.BASE/'2026-12-19-systems-protein-coalitions/profiles/issued.json')['files'][name])) as roster:
                screen.validate(f,roster,len(sites[site]))
                np.testing.assert_array_equal(pack[site][0],f['ends'])
                np.testing.assert_allclose(pack[site][1][0],f['pred'][1],rtol=0.,atol=2.e-12)
                pred[site] = f['ends'],f['pred']
    return sites,pred,previous,shared,cond,stress


def past(site,previous,shared,cond):
    name = site+'.npy'
    new = np.load(prior.checked(m.PARENT/'scores'/name,cond['files'][name]))
    return np.column_stack([old.past(site,previous,shared),new])


def score(root,issued,assessment):
    sites,pred,previous,shared,cond,stress = authenticate(root,issued,assessment)
    labels,_,groups = screen.old.fields(previous['methods'])
    labels = labels+shared['methods']+cond['methods']
    prior.check(len(set(labels))==len(labels)==220078 and len(groups['public'])==590,'Old roster')
    sampled = prior.load_module(screen.old.source.old.ROOT/'fast.py',prior.FAST).sampled
    dest = root/'scores'
    dest.mkdir()
    reader = screen.old.base.reader()
    reports,files = {},{}
    for i,(site,people) in enumerate(sites.items()):
        panel = past(site,previous,shared,cond)
        ends,forecasts = pred[site]
        blocks = np.split(forecasts,ends[:-1],axis=1)
        new = np.empty((len(people),118))
        for j,(key,block) in enumerate(zip(people,blocks,strict=True)):
            y = screen.old.base.targets(reader,prior.SITES,site,key)
            methods,new[j] = screen.losses(block,y,m.NAMES)
        prior.check(np.isfinite(new).all(),'New losses')
        np.testing.assert_allclose(new[:,1],panel[:,labels.index('conditional1041')],rtol=0.,atol=2.e-13)
        path = dest/(site+'.npy')
        with path.open('xb') as f:
            np.save(f,new)
        files[path.name] = prior.digest(path)
        row = evaluate(panel,labels,groups['public'],new,methods,i,stress[site],sampled)
        reports[site] = row
        print(site,{k:round(row[k]['percent'],6) for k in
              ('full','public','conditional1041','direct_vs_original','median_vs_original','uniform_vs_original')},flush=True)
    record = dict(study=1044,plan=m.PLAN,issue=issued,previous=BEFORE,shared=SHARED,conditional=CONDITIONAL,
                  assessment=assessment,methods=methods,files=files,sites=reports,
                  decision=decision(reports),screen_only=True)
    path = dest/'summary.json.gz'
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(record,allow_nan=False).encode(),mtime=0))
    rows = list(table(reports))
    prior.check(len(rows)==396,'Incomplete table')
    with (dest/'comparisons.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(prior.digest(path),flush=True)


if __name__=='__main__':
    score(Path(sys.argv[1]),*sys.argv[2:])
