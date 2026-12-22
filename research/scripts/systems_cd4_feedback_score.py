"""925. Score cell-specific corrections against the complete CD4 field."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
import sys
import numpy as np
from scripts import systems_cd4_feedback as m
from scripts import systems_cd4_reliability_score as earlier
from scripts import systems_cd4_conditional_score as prev
from scripts import systems_cd4_duplicates as audit
from scripts.systems_cd4_transfer import inputs,prior,check

FEATURES = '308dbb456c6e8424f7d59c4ee5d348e59821911be225ad1cfae22bdd12c9e208'
PREVIOUS = 'eedd28e22981d0110999cdf5f1d650634fe4a4cff1310283e0672aa710736fb8'


def roster(past):
    names = past+m.NAMES
    labels,spec = prior.combinations(names)
    target = len(names)-1
    old = prev.prev.old
    public = old.OLDER+old.PUBLIC
    competitors = prior.model.BASE[:12]+prior.model.BASE[14:]+public
    groups = {}
    for key,bank in [('full',names),('separate',names[:-1]),('previous',past),
                     ('individuals',names),('public',public),('conventional_public',competitors)]:
        use = set(bank)
        groups[key] = target,[i for i,(a,b,_) in enumerate(spec) if
            names[a] in use and names[b] in use and i!=target and (key!='individuals' or a==b)]
    for k in ['transfer894',old.m.EIGHT[-1],'neighborhood908','conditional914','shared916',
              'reliable920','dependence910','network915/joint','network915/separate',*m.NAMES[:-1]]:
        groups[k] = target,[names.index(k)]
    return labels,spec,groups


def validate(root,previous,pins):
    check(previous==PREVIOUS and len(pins)==3,'Missing pair or incorrect previous field')
    lock = m.program(root)
    folder = root.parent/'2026-12-19-systems-cd4-reliability-score'
    with gzip.open(inputs.checked(folder/'scores/comparisons.json.gz',previous)) as f:
        last = json.load(f)
    _,_,earlier_names,banks,signature = earlier.validate(folder,last['previous'],last['issued'])
    names = earlier_names+earlier.m.NAMES
    check(last['study']==920 and last['methods']==names and len(last['labels'])==30175 and
          last['lock']==signature,'Changed field')
    fit = root.parent/'2026-12-19-systems-cd4-feedback'
    marker = m.program(fit)
    info = inputs.read(fit/'features.json',FEATURES)
    check(info['lock']==marker and info['plan']==m.PLAN and info['reference']==m.REF,'Changed signals')
    ready = {}
    for i,pin in enumerate(pins):
        record = inputs.read(fit/f'pair{i}.json',pin)
        check(record['study']==924 and record['plan']==m.PLAN and record['lock']==marker and
              record['features']==FEATURES and record['names']==m.NAMES and
              (record['train'],record['test'])==m.previous.split(i),'Inconsistent issue')
        key = f'weights{i}.npz'
        inputs.checked(fit/key,record['files'][key])
        for site in record['test']:
            p,ends,queries = banks[site]
            key = site+'.npz'
            inputs.checked(fit/'features'/key,info['files'][key])
            with np.load(inputs.checked(fit/key,record['files'][key])) as f:
                np.testing.assert_equal(ends,f['ends'])
                check(f['names'].tolist()==m.NAMES,'Wrong columns')
                new = f['pred']
                np.testing.assert_allclose(new,m.projected(new,ends),rtol=0.,atol=2.e-11)
                np.testing.assert_allclose(new[:,0],p[:,names.index('dependence910/absent')],rtol=0.,atol=2.e-12)
            ready[site] = np.column_stack([p,new]),ends,queries
    check(list(ready)==inputs.SITES and sum(len(q[0]) for q in ready.values())==107323,'Incomplete queries')
    return folder,last,names,ready,lock


def evaluate(root,folder,last,names,banks,roster_fn,record,tests):
    """Read historical answers only after all issued predictions have been authenticated."""
    labels,spec,groups = roster_fn(names)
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
    decide = prev.prev.old.old.decision
    output = dict(**record,methods=labels[:banks[inputs.SITES[0]][0].shape[1]],labels=labels,
                  competitions=groups,files=files,sites=sites,copies=identical,decision=decide(sites),
                  **{key:decide(sites,controls) for key,controls in tests.items()})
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


def run(root,previous,pins):
    folder,last,names,banks,lock = validate(root,previous,pins)
    record = dict(study=925,plan=m.PLAN,issued=FEATURES,pairs=pins,lock=lock,previous=previous)
    tests = dict(feedback=['feedback924/'+k for k in ('neural','laboratory','displaced')])
    evaluate(root,folder,last,names,banks,roster,record,tests)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3:])
