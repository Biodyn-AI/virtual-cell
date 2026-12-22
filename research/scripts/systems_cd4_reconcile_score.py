"""947. Compare joint adaptation with the complete earlier CD4 field."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import gzip
import json
import sys

import numpy as np

from scripts import systems_cd4_reconcile as m
from scripts.systems_cd4_scale_score import assess
from scripts.systems_cd4_feedback_score import audit,prev
from scripts.systems_cd4_feedback import inputs,prior,check,projected,SITES


ISSUED = m.ISSUED
PREVIOUS = 'ec882dad986c3d36eb075bae6d293166ba21bfb2e5129916e59b005b3118192e'
old = prev.prev.old
ANCHORS = ['transfer894',old.m.EIGHT[-1],'shared916','reliable920','feedback924',
           'hurdle927','marginal931','precision942','scale943']


def roster(past):
    names = past+m.NAMES
    labels,spec = prior.combinations(names)
    target = len(names)-1
    public = old.OLDER+old.PUBLIC
    competitors = prior.model.BASE[:12]+prior.model.BASE[14:]+public
    groups = {}
    for key,bank in [('full',names),('separate',names[:-1]),('previous',past),
                     ('individuals',names),('public',public),('conventional_public',competitors)]:
        use = set(bank)
        groups[key] = target,[i for i,(a,b,_) in enumerate(spec) if
            names[a] in use and names[b] in use and i!=target and (key!='individuals' or a==b)]
    for k in ANCHORS+m.NAMES[:-1]:
        groups[k] = target,[names.index(k)]
    raw = names.index('scale943/raw')
    groups['raw_full'] = raw,[j for j in range(len(labels)) if j!=raw]
    groups['raw_previous'] = raw,[names.index('precision941/full')]
    return labels,spec,groups


def score(root,pins):
    lock = m.program(root)
    folder = root.parent/'2026-12-19-systems-cd4-scale'
    before = root.parent/'2026-12-19-systems-cd4-precision-score'
    with gzip.open(inputs.checked(folder/'scores/comparisons.json.gz',PREVIOUS)) as f:
        last = json.load(f)
    _,_,past,banks,_ = m.base.validate(before,m.model.PAIRS)
    names = past+m.base.NAMES+m.model.NAMES
    earlier = inputs.read(folder/'issued.json',ISSUED)
    check(last['study']==943 and last['methods']==names and len(last['labels'])==63551 and
          last['lock']==earlier['lock']==m.model.program(folder) and last['issued']==ISSUED and
          earlier['pairs']==m.model.PAIRS and len(pins)==3,'Changed earlier field')
    for i,pin in enumerate(pins):
        record = inputs.read(root/f'pair{i}.json',pin)
        check(record['study']==947 and record['plan']==m.PLAN and record['lock']==lock and
              record['issued']==ISSUED and record['features']==m.earlier.FEATURES and
              record['names']==m.NAMES and (record['train'],record['test'])==m.previous.split(i),'Issue')
        key = f'weights{i}.npz'
        inputs.checked(root/key,record['files'][key])
        for site in record['test']:
            p,ends,query = banks[site]
            key = site+'.npz'
            with np.load(inputs.checked(folder/key,earlier['files'][key])) as f:
                np.testing.assert_equal(ends,f['ends'])
                check(f['names'].tolist()==m.model.NAMES,'Baseline order')
                old = f['pred']
            with np.load(inputs.checked(root/key,record['files'][key])) as f:
                np.testing.assert_equal(ends,f['ends'])
                check(f['names'].tolist()==m.NAMES,'Column order')
                new = f['pred']
                np.testing.assert_allclose(new[:,0],p[:,-1],rtol=0.,atol=2.e-12)
                np.testing.assert_allclose(new,projected(new,ends),rtol=0.,atol=2.e-11)
            banks[site] = np.column_stack([p,old,new]),ends,query
    check(list(banks)==SITES and sum(len(q[0]) for q in banks.values())==107323,'Incomplete queries')
    record = dict(study=947,plan=m.PLAN,issued=ISSUED,lock=lock,previous=PREVIOUS,pairs=pins)
    tests = dict(adaptation=['reconcile947/'+k for k in ('absent','rank','single','rotated')])
    labels,spec,groups = roster(names)
    byname = {k:i for i,k in enumerate(labels)}
    before = [byname[k] for k in last['labels']]
    check(before==groups['previous'][1],'Missing previous combinations')
    dest = root/'scores'
    dest.mkdir()
    raw = prior.prior
    reader = raw.load_module(raw.BANK/'read_targets.py',raw.READER).read_targets
    sites,files,identical = {},{},{}
    def compare(job):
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
        panel = assess(loss,labels,active,index)
        panel.setdefault('distinct',panel['full'])
        print(site,panel['full']['percent'],panel['full']['winner'],flush=True)
        return site,panel,copies,inputs.sha(save)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for site,panel,copies,digest in pool.map(compare,enumerate(inputs.manifest().items())):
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


if __name__=='__main__':
    score(Path(sys.argv[1]),sys.argv[2:])
