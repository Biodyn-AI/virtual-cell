"""914. Compare corrected conditional summaries with all marginal-only controls."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
import sys
import numpy as np
from scripts import systems_cd4_conditional as m
from scripts import systems_cd4_adaptation_score as prev
from scripts import systems_cd4_duplicates as audit
from scripts.systems_cd4_transfer import inputs,prior,check

PREVIOUS = 'bd6d63eb680921230382e8be295cb17f8795d2da89673a6f3c4b86c9115a3374'


def roster(past):
    names = past+m.NAMES
    labels,spec = prior.combinations(names)
    target = len(names)-1
    old = prev.old
    public = old.OLDER+old.PUBLIC
    competitors = prior.model.BASE[:12]+prior.model.BASE[14:]+public
    groups = {}
    for key,bank in [('full',names),('separate',names[:-1]),('previous',past),
                     ('individuals',names),('public',public),('conventional_public',competitors)]:
        use = set(bank)
        groups[key] = target,[i for i,(a,b,_) in enumerate(spec) if
            names[a] in use and names[b] in use and i!=target and (key!='individuals' or a==b)]
    for k in ['transfer894',old.m.EIGHT[-1],old.m.NAMES[-1],prev.prev.m.NAMES[-1],
              prev.m.LOCAL[-1],*prev.m.NAMES,*m.NAMES[:-1]]:
        groups[k] = target,[names.index(k)]
    for new,k in zip(m.NAMES[:-1],prev.m.NAMES[:-1],strict=True):
        groups['change/'+new] = names.index(new),[names.index(k)]
    return labels,spec,groups


def validate(root,previous,pins):
    check(len(pins)==3 and previous==PREVIOUS,'Missing pair or wrong field')
    lock = m.rep.program(root)
    folder = root.parent/'2026-12-19-systems-cd4-adaptation'
    with gzip.open(inputs.checked(folder/'scores/comparisons.json.gz',previous)) as f:
        last = json.load(f)
    _,_,earlier,banks = prev.validate(folder,last['previous'],last['pairs'])
    names = earlier+prev.m.LOCAL+prev.m.NAMES
    check(last['study']==910 and last['methods']==names and len(last['labels'])==19097,'Changed field')
    ready = {}
    for i,pin in enumerate(pins):
        record = inputs.read(root/f'pair{i}.json',pin)
        check(record['study']==914 and record['plan']==m.rep.PLAN and record['lock']==lock and
              record['dependent']==m.DEP and record['local']==m.LOCAL and
              (record['train'],record['test'])==m.previous.split(i),'Inconsistent issue')
        key = f'weights{i}.npz'
        inputs.checked(root/key,record['files'][key])
        for site in record['test']:
            p,ends,queries = banks[site]
            key = site+'.npz'
            with np.load(inputs.checked(root/key,record['files'][key])) as f:
                np.testing.assert_equal(ends,f['ends'])
                check(f['names'].tolist()==m.NAMES,'Wrong columns')
                new = f['pred']
                np.testing.assert_allclose(new,m.projected(new,ends),rtol=0.,atol=2.e-11)
                np.testing.assert_allclose(new[:,0],p[:,names.index(prev.m.NAMES[0])],rtol=0.,atol=2.e-12)
            ready[site] = np.column_stack([p,new]),ends,queries
    check(list(ready)==m.SITES and sum(len(q[0]) for q in ready.values())==107323,'Incomplete queries')
    return folder,last,names,ready


def run(root,previous,pins):
    folder,last,names,banks = validate(root,previous,pins)
    labels,spec,groups = roster(names)
    byname = {k:i for i,k in enumerate(labels)}
    before = [byname[k] for k in last['labels']]
    check(before==groups['previous'][1],'Missing previous combinations')
    dest = root/'scores'
    dest.mkdir()
    raw = prior.prior
    reader = raw.load_module(raw.BANK/'read_targets.py',raw.READER).read_targets
    sites,files,identical = {},{},{}
    def assess(job):
        index,(site,metadata) = job
        p,ends,query = banks[site]
        active = groups.copy()
        target,other = groups['full']
        tied,nearest,gap = audit.matches(p,spec,target)
        copies = dict(tied=tied,closest=labels[nearest],gap=gap)
        if tied:
            active['distinct'] = target,[k for k in other if k not in tied]
        rows = []
        for key,z,v in zip(metadata,np.split(p,ends[:-1]),query,strict=True):
            actual = reader(site,key)
            np.testing.assert_equal(actual[:,1],v[:,5])
            rows.append(prior.losses(z,inputs.ranks(actual[:,0]),spec))
        loss = np.stack(rows)
        oldfile = inputs.checked(folder/'scores'/(site+'.npy'),last['files'][site])
        np.testing.assert_allclose(loss[:,before],np.load(oldfile),rtol=0.,atol=2.e-13)
        save = dest/(site+'.npy')
        with save.open('xb') as f:
            np.save(f,loss)
        panel = prior.assess(loss,labels,active,index)
        panel.setdefault('distinct',panel['full'])
        print(site,panel['full']['percent'],panel['full']['winner'],flush=True)
        return site,panel,copies,inputs.sha(save)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for site,panel,copies,digest in pool.map(assess,enumerate(inputs.manifest().items())):
            sites[site],identical[site],files[site] = panel,copies,digest
    decide = prev.old.old.decision
    output = dict(study=914,plan=m.rep.PLAN,pairs=pins,previous=previous,
                  methods=names+m.NAMES,labels=labels,competitions=groups,files=files,
                  sites=sites,copies=identical,decision=decide(sites),
                  conditional=decide(sites,[prev.m.NAMES[-1],*m.NAMES[:2]]))
    path = dest/'comparisons.json.gz'
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(output,allow_nan=False).encode(),mtime=0))
    with (dest/'summary.csv').open('x') as out:
        writer = csv.writer(out,lineterminator='\n')
        writer.writerow(['site','comparison','model','winner','rank','count','mse','rival_mse','gain_pct',
                         'min_omission_pct','draws','lower_991667_pct','upper_991667_pct'])
        for site,entries in sites.items():
            for k,r in entries.items():
                for size,levels in r['percent_limits'].items():
                    writer.writerow([site,k,r['model'],r['winner'],r['rank'],r['rivals'],r['loss'],r['rival'],
                                     r['percent'],min(r['omissions']),size,*levels['family']])
    print('Saved',inputs.sha(path),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3:])
