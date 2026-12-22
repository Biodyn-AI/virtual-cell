"""1048. Paired historical assessment of rank estimates and adaptation controls."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scripts import protein1048_issue as issue
from scripts import protein1044_score as old
from scripts.protein1044_score import screen,prior,table

SCALE = 'ebebb6e86d40a33ba68e179be2d05f89f7d9a7cfebc1d8cb435d6ac30ff0dfd3'
LOCK = 'c7be22f73cdf10aa5496508d4bb7f0e066ca4be02e86d7078db7d2fe061ea566'
ATTRIBUTION = ('full','previous',*issue.NAMES[1:5],'direct_vs_fixed','direct_vs_clean','direct_vs_unadapted')


def evaluate(panel,labels,public,new,extra,methods,index,stress,sampled,sizes=screen.old.ceiling.DRAWS):
    rows = screen.evaluate(panel,labels,public,new,methods,index,stress,sampled,sizes)
    rows.pop(screen.DIRECT)
    counts = {n:screen.old.ceiling.counts(len(panel),index,n) for n in sizes}
    fixed = screen.old.base.fixed
    for name in ('shared1037','conditional1041','transport1044'):
        rows[name] = fixed(new[:,0],panel[:,labels.index(name)],name,counts)
    key = 'conditional1041/direct_joint'
    rows['direct_vs_original'] = fixed(new[:,7],panel[:,labels.index(key)],key,counts)
    key = 'transport1044/direct'
    for j,k in enumerate(('direct','fixed','clean'),7):
        rows[k+'_vs_scale'] = fixed(new[:,j],panel[:,labels.index(key)],key,counts)
        if j>7:
            rows['direct_vs_'+k] = fixed(new[:,7],new[:,j],methods[j],counts)
    for j,k in enumerate(('unadapted','displaced')):
        rows['direct_vs_'+k] = fixed(new[:,7],extra[:,j],'raw/'+k,counts)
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
    for kind,pin in [('net',issue.NET),('issue',LOCK),('score',assessment)]:
        issue.net.frozen(root,kind,pin)
    scale = old.old.load_record(issue.PARENT/'scores/summary.json.gz',SCALE)
    prior.checked(prior.REPO/'results/protein1044_scores.json.gz',SCALE)
    sites,pack,previous,shared,cond,stress = old.authenticate(issue.PARENT,issue.ISSUE,scale['assessment'])
    prior.checked(prior.REPO/'results/protein1048_issued.json',issued)
    receipt = prior.read(prior.checked(root/'issued.json',issued))
    prior.check(receipt['study']==1048 and receipt['plan']==issue.net.PLAN and receipt['lock']==LOCK
                and receipt['parent']==issue.ISSUE and receipt['names']==issue.NAMES
                and receipt['sites']==list(sites),'Study and roster')
    records = prior.read(prior.checked(root/'profiles/issued.json',receipt['profiles']))
    pred = {}
    for i,(pair,pin) in enumerate(zip(screen.old.base.PAIRS,receipt['pairs'],strict=True)):
        source = root/str(i)
        proof = prior.read(prior.checked(source/'issued.json',pin))
        prior.check(proof['pair']==list(pair) and set(proof['allowed'])==set(sites)-set(pair) and
                    proof['profiles']==receipt['profiles'] and proof['parent']==issue.ISSUE and
                    proof['lock']==LOCK and proof['names']==issue.NAMES,'Pair excluded')
        for site in pair:
            name = site+'.npz'
            with np.load(prior.checked(source/name,proof['files'][name])) as f, \
                 np.load(prior.checked(root/'profiles'/name,records['files'][name])) as roster:
                screen.validate(f,roster,len(sites[site]))
                np.testing.assert_array_equal(pack[site][0],f['ends'])
                direct = roster['pred']
                np.testing.assert_array_equal(f['pred'][7:],direct[:3])
                pred[site] = f['ends'],f['pred'],direct[3:5]
    return sites,pred,(previous,shared,cond,scale),stress


def past(site,banks):
    name = site+'.npy'
    new = np.load(prior.checked(issue.PARENT/'scores'/name,banks[-1]['files'][name]))
    return np.column_stack([old.past(site,*banks[:3]),new])


def score(root,issued,assessment):
    sites,pred,banks,stress = authenticate(root,issued,assessment)
    labels,_,groups = screen.old.fields(banks[0]['methods'])
    for item in banks[1:]:
        labels.extend(item['methods'])
    prior.check(len(set(labels))==len(labels)==220196 and len(groups['public'])==590,'Old roster')
    sampled = prior.load_module(screen.old.source.old.ROOT/'fast.py',prior.FAST).sampled
    dest = root/'scores'
    dest.mkdir()
    reader = screen.old.base.reader()
    reports,files = {},{}
    for i,(site,people) in enumerate(sites.items()):
        panel = past(site,banks)
        ends,forecasts,other = pred[site]
        blocks = np.split(forecasts,ends[:-1],axis=1)
        raw = np.split(other,ends[:-1],axis=1)
        new,extra = np.empty((len(people),118)),np.empty((len(people),2))
        for j,(key,block,compare) in enumerate(zip(people,blocks,raw,strict=True)):
            y = screen.old.base.targets(reader,prior.SITES,site,key)
            methods,new[j] = screen.losses(block,y,issue.NAMES)
            extra[j] = ((compare-y)**2).mean((1,2))
        prior.check(np.isfinite(new).all() and np.isfinite(extra).all(),'New losses')
        path = dest/(site+'.npz')
        files[path.name] = issue.bank.save(path,losses=new,extra=extra)
        row = evaluate(panel,labels,groups['public'],new,extra,methods,i,stress[site],sampled)
        reports[site] = row
        print(site,{k:round(row[k]['percent'],6) for k in
              ('full','public','transport1044','direct_vs_scale','direct_vs_unadapted','direct_vs_fixed',
               'direct_vs_clean')},flush=True)
    record = dict(study=1048,plan=issue.net.PLAN,issue=issued,parent=SCALE,
                  assessment=assessment,methods=methods,files=files,sites=reports,
                  decision=decision(reports),screen_only=True)
    path = dest/'summary.json.gz'
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(record,allow_nan=False).encode(),mtime=0))
    rows = list(table(reports))
    prior.check(len(rows)==444,'Incomplete table')
    with (dest/'comparisons.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(prior.digest(path),flush=True)


if __name__=='__main__':
    score(Path(sys.argv[1]),*sys.argv[2:])
