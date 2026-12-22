"""943. Evaluate the scale change against every prior and new estimate."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import gzip
import json
import sys

import numpy as np

from scripts import systems_cd4_scale as m
from scripts.systems_cd4_feedback_score import audit,prev
from scripts.systems_cd4_feedback import inputs,prior,check,projected,SITES


ISSUED = '9fa8a209462ff6fa87ec321aa3a3fc3db1847f750daa884c42d840975f7bcee2'
PREVIOUS = 'b14f006cc2ad31ab36209d5a6f180b3419466a4a4cf4e1d2d0133804b46a2ad9'
old = prev.prev.old
ANCHORS = ['transfer894',old.m.EIGHT[-1],'shared916','reliable920','feedback924',
           'hurdle927','marginal931','precision942']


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
    raw = names.index(m.NAMES[0])
    groups['raw_full'] = raw,[j for j in range(len(labels)) if j!=raw]
    groups['raw_previous'] = raw,[names.index('precision941/full')]
    return labels,spec,groups


def assess(panel,labels,groups,index,sizes=(16384,65536)):
    """Use one score matrix per draw block and take minima over contiguous ranges."""
    rows = prior.assess(panel,labels,groups,index,())
    n = len(panel)
    # Each bit identifies eligibility for one comparison. Sorting makes the
    # large overlapping groups cheap to scan without copying full matrices.
    check(len(groups)<=63,'Too many groups for this sort')
    mask = np.zeros(len(labels),np.int64)
    for i,(_,ids) in enumerate(groups.values()):
        mask[ids] |= 1<<i
    order = np.argsort(mask)
    bank = np.ascontiguousarray(panel[:,order])
    ranges = {}
    for i,key in enumerate(groups):
        member = (mask[order]&(1<<i))!=0
        stops = np.flatnonzero(np.diff(np.r_[False,member,False]))
        ranges[key] = [slice(a,b) for a,b in stops.reshape(-1,2)]
    for draws in sizes:
        plan = np.random.default_rng([866,index,draws]).multinomial(n,[1/n]*n,draws)/n
        best = {k:np.empty(draws) for k in groups}
        for start in range(0,draws,128):
            sl = slice(start,start+128)
            loss = plan[sl]@bank
            for key,spans in ranges.items():
                best[key][sl] = np.minimum.reduce([loss[:,r].min(1) for r in spans])
        for key,(j,_) in groups.items():
            gain = best[key]-plan@panel[:,j]
            for field,value in [('limits',gain),('percent_limits',100*gain/best[key])]:
                rows[key][field][str(draws)] = {level:np.quantile(value,[q,1-q]).tolist()
                                                for level,q in prior.LEVELS.items()}
    return rows


def score(root):
    lock = m.program(root)
    folder = root.parent/'2026-12-19-systems-cd4-precision-score'
    with gzip.open(inputs.checked(folder/'scores/comparisons.json.gz',PREVIOUS)) as f:
        last = json.load(f)
    _,_,past,banks,signature = m.transfer.validate(folder,m.PAIRS)
    names = past+m.transfer.NAMES
    check(last['study']==942 and last['methods']==names and len(last['labels'])==60501 and
          last['lock']==signature and last['pairs']==m.PAIRS,'Previous field')
    note = inputs.read(root/'issued.json',ISSUED)
    check(note['study']==943 and note['pairs']==m.PAIRS and note['lock']==lock and
          note['plan']==m.PLAN and note['names']==m.NAMES,'Scale issue')
    for s in SITES:
        p,ends,queries = banks[s]
        key = s+'.npz'
        with np.load(inputs.checked(root/key,note['files'][key])) as f:
            np.testing.assert_equal(ends,f['ends'])
            check(f['names'].tolist()==m.NAMES,'Column order')
            new = f['pred']
            np.testing.assert_allclose(new,projected(new,ends),rtol=0.,atol=2.e-11)
        banks[s] = np.column_stack([p,new]),ends,queries
    record = dict(study=943,plan=m.PLAN,issued=ISSUED,lock=lock,previous=PREVIOUS)
    tests = dict(scale=['precision942','scale943/single','scale943/rotated'])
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
    score(Path(sys.argv[1]))
