"""910. Reselect all competitors separately for the two registered predictors."""
from pathlib import Path
import csv
import gzip
import json
import sys
import numpy as np
from scripts import systems_cd4_adaptation as m
from scripts import systems_cd4_invariant_score as prev
from scripts import systems_cd4_transport_score as old
from scripts import systems_cd4_duplicates as audit
from scripts.systems_cd4_transfer import inputs,prior,check

PREVIOUS = '05cb6556199ff54daa8c837c9ebcee7b90a376fba3ad5221dd8766ab41ecaee6'
LOCAL = '4b3a667b659adc982ac4f550fef2519f369d54596e0af1ce3519051a81ec16c1'
TARGETS = [('',m.NAMES[-1]),('local:',m.LOCAL[-1])]


def roster(past):
    names = past+m.LOCAL+m.NAMES
    labels,spec = prior.combinations(names)
    public = old.OLDER+old.PUBLIC
    competitors = prior.model.BASE[:12]+prior.model.BASE[14:]+public
    groups = {}
    for prefix,name in TARGETS:
        target = names.index(name)
        for key,bank in [('full',names),('separate',set(names)-{name}),('previous',past),
                         ('individuals',names),('public',public),('conventional_public',competitors)]:
            use = set(bank)
            groups[prefix+key] = target,[i for i,(a,b,_) in enumerate(spec) if
                names[a] in use and names[b] in use and i!=target and (key!='individuals' or a==b)]
        for other in ['transfer894',old.m.EIGHT[-1],old.m.NAMES[-1],prev.m.NAMES[-1],*m.LOCAL,*m.NAMES]:
            if name!=other:
                groups[prefix+other] = target,[names.index(other)]
    return labels,spec,groups


def validate(root,previous,pins):
    check(len(pins)==3 and previous==PREVIOUS,'Missing pair or wrong field')
    lock = m.dep.program(root)
    folder = root.parent/'2026-12-19-systems-cd4-invariant'
    with gzip.open(inputs.checked(folder/'scores/comparisons.json.gz',previous)) as f:
        last = json.load(f)
    _,_,earlier,banks = prev.validate(folder,last['previous'],last['pairs'])
    names = earlier+prev.m.NAMES
    check(last['study']==904 and last['methods']==names and len(last['labels'])==15251,'Changed field')
    directory,meta = m.local_archive(root,LOCAL)
    ready = {}
    for i,pin in enumerate(pins):
        record = inputs.read(root/f'pair{i}.json',pin)
        check(record['study']==910 and record['plan']==m.dep.PLAN and record['lock']==lock and
              record['dependent']==m.DEP and record['local']==LOCAL and
              (record['train'],record['test'])==m.previous.split(i),'Inconsistent issue')
        key = f'weights{i}.npz'
        inputs.checked(root/key,record['files'][key])
        for site in record['test']:
            p,ends,queries = banks[site]
            combined = [p]
            key = site+'.npz'
            for path,pin,columns in [(directory,meta['files'][key],m.LOCAL),(root,record['files'][key],m.NAMES)]:
                with np.load(inputs.checked(path/key,pin)) as f:
                    np.testing.assert_equal(ends,f['ends'])
                    check(f['names'].tolist()==columns,'Wrong columns')
                    new = f['pred']
                    np.testing.assert_allclose(new,m.projected(new,ends),rtol=0.,atol=2.e-11)
                    combined.append(new)
            ready[site] = np.column_stack(combined),ends,queries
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
    for index,(site,metadata) in enumerate(inputs.manifest().items()):
        p,ends,query = banks[site]
        active = groups.copy()
        identical[site] = {}
        for prefix,name in TARGETS:
            target,other = groups[prefix+'full']
            tied,nearest,gap = audit.matches(p,spec,target)
            identical[site][name] = dict(tied=tied,closest=labels[nearest],gap=gap)
            if tied:
                active[prefix+'distinct'] = target,[k for k in other if k not in tied]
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
        files[site] = inputs.sha(save)
        sites[site] = prior.assess(loss,labels,active,index)
        for prefix,name in TARGETS:
            panel = sites[site]
            panel.setdefault(prefix+'distinct',panel[prefix+'full'])
            print(site,name,panel[prefix+'full']['percent'],panel[prefix+'full']['winner'],flush=True)
    decide = old.old.decision
    output = dict(study=910,plan=m.dep.PLAN,pairs=pins,previous=previous,local=LOCAL,
                  methods=names+m.LOCAL+m.NAMES,labels=labels,competitions=groups,files=files,
                  sites=sites,copies=identical,decision=decide(sites),
                  reference=decide(sites,['local:'+k for k in ('full','separate','previous')]),
                  conditional=decide(sites,m.NAMES[:2]),local_block=decide(sites,[m.NAMES[3]]))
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
