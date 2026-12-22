"""920. Score weights from reference reliability on the original CD4 queries."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
import sys
import numpy as np
from scripts import systems_cd4_reliability as m
from scripts import systems_cd4_shared_score as shared
from scripts import systems_cd4_conditional_score as prev
from scripts import systems_cd4_duplicates as audit
from scripts.systems_cd4_transfer import inputs,prior,check

ISSUED = '649d42e13b09b8b770ada69d64002c2392ab977bba9ff23f850fb1e72a5ab1c5'
PREVIOUS = 'bd88fcb2c647a1247ea1bc53edc561e34173c22582e0535b66d352fce19554ae'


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
              'shared916/separate','network915/joint','network915/separate',*m.NAMES[:-1]]:
        groups[k] = target,[names.index(k)]
    return labels,spec,groups


def combine(p,ends,lab,person,joint,solo):
    anchor = p[:,[0,2,3]]
    counts = np.diff(np.r_[0,ends])
    personal = np.sum(anchor*np.repeat(m.attenuate(person),counts,axis=0),axis=1)
    return np.column_stack([anchor@m.attenuate(joint),anchor@m.attenuate(solo),personal,
                            anchor@lab,p[:,1:]@lab,anchor@np.array([.6,.2,.2]),anchor@m.attenuate(lab)])


def validate(root,previous,pin):
    check(previous==PREVIOUS and pin==ISSUED,'Wrong historical or new predictions')
    lock = m.program(root)
    folder = root.parent/'2026-12-19-systems-cd4-shared-score'
    with gzip.open(inputs.checked(folder/'scores/comparisons.json.gz',previous)) as f:
        last = json.load(f)
    _,_,earlier,banks,signature = shared.validate(folder,last['previous'],last['issued'])
    names = earlier+shared.m.NAMES
    check(last['study']==916 and last['methods']==names and len(last['labels'])==27270 and
          last['lock']==signature,'Changed field')
    fit = root.parent/'2026-12-19-systems-cd4-reliability'
    record = inputs.read(fit/'issued.json',pin)
    check(record['study']==919 and record['plan']==m.PLAN and record['lock']==m.program(fit) and
          record['net']==last['issued'],'Changed reference issue')
    ready = {}
    cols = [names.index(k) for k in ['eight/transfer894','neighborhood908',
                                      'network915/joint','network915/separate']]
    for site in inputs.SITES:
        p,ends,queries = banks[site]
        key = site+'.npz'
        with np.load(inputs.checked(fit/key,record['files'][key])) as f:
            y = inputs.cohort(site)[1]
            np.testing.assert_array_equal(m.partition(len(ends)),f['order'])
            observed = np.take_along_axis(y,f['order'],axis=1).reshape(len(y),8,16)
            gram = m.moments(f['pred'],observed)
            np.testing.assert_array_equal(gram,f['gram'])
            weights = m.weights(gram)
            for k,w in zip(['lab','person','joint','solo'],weights,strict=True):
                np.testing.assert_allclose(w,f[k],rtol=0.,atol=2.e-12)
            new = combine(p[:,cols],ends,*weights)
            np.testing.assert_allclose(new,prev.m.projected(new,ends),rtol=0.,atol=2.e-11)
        ready[site] = np.column_stack([p,new]),ends,queries
    check(sum(len(q[0]) for q in ready.values())==107323,'Incomplete queries')
    return folder,last,names,ready,lock


def run(root,previous,pin):
    folder,last,names,banks,lock = validate(root,previous,pin)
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
    decide = prev.prev.old.old.decision
    output = dict(study=920,plan=m.PLAN,issued=pin,lock=lock,previous=previous,
                  methods=names+m.NAMES,labels=labels,competitions=groups,files=files,
                  sites=sites,copies=identical,decision=decide(sites),
                  reliability=decide(sites,['shared916','reliable920/fixed']))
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
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
