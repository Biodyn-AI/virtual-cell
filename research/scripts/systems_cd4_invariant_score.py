"""904. Assess personalized CD4 estimates with scale information withheld."""
from pathlib import Path
import csv
import gzip
import json
import sys
import numpy as np
from scripts import systems_cd4_invariant as m
from scripts import systems_cd4_personal_score as personal
from scripts import systems_cd4_transport_score as old
from scripts import systems_cd4_duplicates as audit
from scripts.systems_cd4_transfer import inputs,prior,check


def roster(past):
    names = past+m.NAMES
    labels,spec = prior.combinations(names)
    def group(subset,chosen=m.NAMES[-1],individual=False):
        j = names.index(chosen)
        subset = set(subset)
        return j,[k for k,(a,b,_) in enumerate(spec) if j!=k and names[a] in subset
                  and names[b] in subset and (not individual or a==b)]
    public = old.OLDER+old.PUBLIC
    competitors = prior.model.BASE[:12]+prior.model.BASE[14:]+public
    groups = dict(full=group(names),separate=group(names[:-1]),previous=group(past),
                  individuals=group(names,individual=True),public=group(public),
                  conventional_public=group(competitors))
    for k in ['transfer894',old.m.EIGHT[-1],old.m.NAMES[-1],'personal903',*m.NAMES[:-1]]:
        groups[k] = (len(names)-1,[names.index(k)])
    for mode in m.MODES:
        network = m.NET[mode][-1]
        prefix = mode+'_neural_'
        for key,bank in [('full',names),('previous',past),('conventional',competitors)]:
            groups[prefix+key] = group(bank,network)
        for key,k in zip(['shared','regression','displaced','change'],
                         m.NET[mode][-4:-1]+[m.personal.NET[-1]],strict=True):
            groups[prefix+key] = (names.index(network),[names.index(k)])
    relative = m.BLENDS['relative']
    for key,k in zip(['shared','regression','displaced','change'],relative[:-1]+['personal903'],strict=True):
        groups['relative_'+key] = (names.index(relative[-1]),[names.index(k)])
    groups['relative_previous'] = group(past,relative[-1])
    return labels,spec,groups


def validate(root,previous,pins):
    check(len(pins)==3,'Missing pair')
    lock = m.program(root)
    folder = root.parent/'2026-12-19-systems-cd4-personal'
    with gzip.open(inputs.checked(folder/'scores/comparisons.json.gz',previous)) as f:
        last = json.load(f)
    _,_,earlier,banks = personal.validate(folder,last['previous'],last['pairs'])
    names = earlier+m.personal.NAMES
    check(last['study']==903 and last['methods']==names and len(last['labels'])==9322,'Wrong field')
    ready = {}
    for i,pin in enumerate(pins):
        record = inputs.read(root/f'pair{i}.json',pin)
        check(record['study']==904 and record['plan']==m.PLAN and record['lock']==lock and
              (record['train'],record['test'])==m.previous.split(i),'Inconsistent issue')
        for mode in m.MODES:
            for seed in m.SEEDS:
                key = f'weights{i}_{mode}_{seed}.npz'
                inputs.checked(root/key,record['files'][key])
        for site in record['test']:
            p,ends,queries = banks[site]
            combined = [p]
            for mode in m.MODES:
                key = f'{mode}_{site}.npz'
                with np.load(inputs.checked(root/key,record['files'][key])) as f:
                    np.testing.assert_equal(ends,f['ends'])
                    check(f['net'].tolist()==m.NET[mode],'Wrong columns')
                    new = personal.combine(p[:,names.index(old.m.EIGHT[-1])],f['pred'],f['individual'])
                    np.testing.assert_allclose(new,old.m.projected(new,ends),rtol=0.,atol=2.e-11)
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
        target = groups['full'][0]
        tied,nearest,gap = audit.matches(p,spec,target)
        identical[site] = dict(tied=tied,closest=labels[nearest],gap=gap)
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
        active = groups.copy()
        if tied:
            active['distinct'] = target,[k for k in groups['full'][1] if k not in tied]
        sites[site] = prior.assess(loss,labels,active,index)
        if not tied:
            sites[site]['distinct'] = sites[site]['full']
        print(site,len(tied),sites[site]['full']['percent'],sites[site]['full']['winner'],flush=True)
    decide = old.old.decision
    matched = m.BLENDS["ordinal"]
    output = dict(study=904,plan=m.PLAN,pairs=pins,previous=previous,
                  methods=names+m.NAMES,labels=labels,competitions=groups,files=files,
                  sites=sites,copies=identical,decision=decide(sites),
                  repair=decide(sites,["personal903",old.m.EIGHT[-1]]),
                  personal=decide(sites,[matched[0],matched[2]]),similarity=decide(sites,[matched[1]]))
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
