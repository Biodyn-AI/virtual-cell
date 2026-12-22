"""900. Compare transfer, reference supplies and larger public ensembles by participant."""
from pathlib import Path
import csv
import gzip
import json
import sys
import numpy as np
from scripts import systems_cd4_transport_test as m
from scripts import systems_cd4_transfer_score as old
from scripts import systems_cd4_duplicates as audit
from scripts.systems_cd4_transfer import inputs,prior,check

OLDER = inputs.PUBLIC+prior.dpt.METHODS
PUBLIC = m.engines.METHODS
ORIGINAL = 'd45fb7a0ebcc9a24eb60ae4dbab32d2f1aabf009eb1f374d41eba34f74a6252c'


def roster(past):
    names = past+PUBLIC+m.NAMES
    labels,spec = prior.combinations(names)
    check(len(labels)==len(set(labels)),'Duplicate names')
    def group(subset,chosen=m.NAMES[-1],individual=False):
        j = names.index(chosen)
        subset = set(subset)
        return j,[k for k,(a,b,_) in enumerate(spec) if j!=k and names[a] in subset
                  and names[b] in subset and (not individual or a==b)]
    conventional = prior.model.BASE[:12]+prior.model.BASE[14:]
    groups = dict(full=group(names),separate=group(names[:-1]),previous=group(past),
                  individuals=group(names,individual=True),public=group(OLDER+PUBLIC),
                  conventional_public=group(conventional+OLDER+PUBLIC),eight_public=group(PUBLIC),
                  eight_full=group(names,m.EIGHT[-1]),eight_previous=group(past,m.EIGHT[-1]))
    for k in ['transfer894',*PUBLIC,*m.NAMES[:-1]]:
        groups[k] = (len(names)-1,[names.index(k)])
    for key,new,base in [('tabicl_change',PUBLIC[1],OLDER[1]),('dpt_change',PUBLIC[4],OLDER[4]),
                         ('transfer_change',m.EIGHT[-1],'transfer894')]:
        groups[key] = (names.index(new),[names.index(base)])
    return labels,spec,groups


def validate(root,public,pins):
    check(len(pins)==3,'Missing pair')
    lock = m.program(root)
    folder = root.parent/'2026-12-19-systems-cd4-transfer'
    names,banks = old.load_banks(folder)
    names = names+m.previous.METHODS
    info = inputs.read(m.engines.ROOT/'predictions/issued.json',public)
    check(info['methods']==PUBLIC and info['lock']==m.PUBLIC_LOCK and info['join']==m.JOIN,'Engine mismatch')
    ready = {}
    for i,pin in enumerate(pins):
        record = inputs.read(root/f'pair{i}.json',pin)
        check(record['public']==public and record['maps']==m.ISSUE and record['lock']==lock and
              (record['train'],record['test'])==m.previous.split(i),'Inconsistent issue')
        with np.load(inputs.checked(root/f'learn{i}.npz',record['fit'])) as f:
            weights = f['beta']
            np.testing.assert_equal(record['weights'],weights)
            for s in record['train']:
                check(f[s].shape==(len(banks[s][0]),len(m.BASE)),'Inner fit missing')
        for s in record['test']:
            earlier,ends,queries = banks[s]
            file = m.engines.ROOT/'predictions'/(s+'.npz')
            with np.load(inputs.checked(file,info['files'][file.name])) as f:
                large = f['pred']
                np.testing.assert_equal(ends,f['ends'])
            with np.load(inputs.checked(root/file.name,record['files'][s])) as f:
                pred = f['pred']
                np.testing.assert_equal(ends,f['ends'])
                check(f['methods'].tolist()==m.NAMES,'Wrong columns')
            np.testing.assert_allclose(pred[:,-4:],pred[:,9:20]@weights.T,rtol=0.,atol=2.e-11)
            ready[s] = np.column_stack([earlier,large,pred]),ends,queries
    check(list(ready)==m.SITES and sum(len(q[0]) for q in ready.values())==107323,'Incomplete queries')
    return folder,names,ready


def run(root,public,pins):
    folder,names,banks = validate(root,public,pins)
    labels,spec,groups = roster(names)
    with gzip.open(inputs.checked(folder/'scores/comparisons.json.gz',ORIGINAL)) as f:
        last = json.load(f)
    check(last['methods']==names and len(last['labels'])==2147,'Wrong comparison')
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
    evidence = old.decision(sites,m.CAL[:3])
    output = dict(study=900,plan=m.maps.PLAN,public=public,pairs=pins,previous=ORIGINAL,
                  methods=names+PUBLIC+m.NAMES,labels=labels,competitions=groups,files=files,
                  sites=sites,copies=identical,decision=old.decision(sites),transport=evidence)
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
