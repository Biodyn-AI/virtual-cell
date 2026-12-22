"""Study 894. Require the previous paired comparison to replay before scoring."""
from pathlib import Path
import gzip
import json
import sys
import numpy as np

from scripts import systems_cd4_transfer as model
from scripts.systems_cd4_transfer import inputs,prior,check

PREV = '55c8d59404308a107ff54fd45e84bd400bc72c21e055543b880add8ab3d88aab'
PAIRS = [
    "9dfa908f1d7cba770d6fe79799b7894aa3c27144b8e196bf08882558fa4197c7",
    "6b11b303633cc3cf3933b8f56a74f4cc960008dc98e9a6b988c864aebc29a012",
    "90db06713dbce977fff838ad69e473951d772ac9d5c16a6550ec380ab5965e8f"
]


def fields(earlier):
    names = earlier+model.METHODS
    labels,spec = prior.combinations(names)
    chosen = len(names)-1
    def select(group,singles=False):
        selected = set(group)
        return chosen,[k for k,(i,j,_) in enumerate(spec) if k!=chosen and
                       names[i] in selected and names[j] in selected and (not singles or i==j)]
    groups = dict(full=select(names),separate=select(names[:-1]),previous=select(earlier),
                  individuals=select(names,True),controls=select(model.METHODS[:-1]),
                  public=select(inputs.PUBLIC+prior.dpt.METHODS))
    for k in [prior.PRIMARY,*model.METHODS[:-1]]:
        groups[k] = (chosen,[names.index(k)])
    return labels,spec,groups


def decision(sites,keys=('full','separate','previous')):
    yes = [s for s,g in sites.items() if all(prior.stable(g[k]) for k in keys)]
    no = [s for s,g in sites.items() if any(q['family'][1]<0 for k in keys for q in g[k]['limits'].values())]
    pairs = [model.split(i)[1] for i in range(3) if set(model.split(i)[1])<=set(yes)]
    return dict(sites=yes,adverse=no,pairs=pairs,qualifies=bool(pairs) and not no)


def load_banks(root):
    lock = model.program(root)
    names,banks = model.source()
    saved = {}
    for i,pin in enumerate(PAIRS):
        meta = inputs.read(root/f'pair{i}.json',pin)
        check((meta['train'],meta['test'])==model.split(i) and meta['program']==lock,'Changed pair')
        for s in meta['test']:
            estimates,ends,queries = banks[s]
            file = inputs.checked(root/(s+'.npz'),meta['files'][s])
            inputs.checked(root/'first'/file.name,meta['files'][s])
            with np.load(file) as f:
                np.testing.assert_equal(ends,f['ends'])
                check(f['methods'].tolist()==model.METHODS,'Changed forecasts')
                p = f['pred']
            for row in np.split(p,ends[:-1]):
                n = len(row)
                check(abs(row.mean(0)-.5).max()<2.e-12 and
                      (np.sort(row,axis=0).cumsum(0)-(np.arange(1,n+1)**2/(2*n))[:,None]).min()>-2.e-10,
                      'Infeasible ranks')
            saved[s] = np.column_stack([estimates,p]),ends,queries
    check(list(saved)==model.SITES and sum(len(r[0]) for r in saved.values())==107323,'Membership')
    return names,saved


def run(root):
    names,banks = load_banks(root)
    labels,spec,groups = fields(names)
    old = prior.ROOT/'scores'
    with gzip.open(inputs.checked(old/'comparisons.json.gz',PREV)) as f:
        previous = json.load(f)
    check(previous['methods']==names and previous['labels']==prior.combinations(names)[0],'Changed bank')
    lookup = {name:i for i,name in enumerate(labels)}
    before = [lookup[k] for k in previous['labels']]
    check(len(labels)==len(lookup),'Duplicate')
    folder = root/'scores'
    folder.mkdir()
    raw = prior.prior
    reader = raw.load_module(raw.BANK/'read_targets.py',raw.READER).read_targets
    sites,files = {},{}
    for index,(s,metadata) in enumerate(inputs.manifest().items()):
        p,ends,queries = banks[s]
        panel = []
        for key,z,v in zip(metadata,np.split(p,ends[:-1]),queries,strict=True):
            target = reader(s,key)
            np.testing.assert_equal(target[:,1],v[:,5])
            panel.append(prior.losses(z,inputs.ranks(target[:,0]),spec))
        panel = np.stack(panel)
        study889 = np.load(inputs.checked(old/(s+'.npy'),previous['files'][s]))
        np.testing.assert_allclose(panel[:,before],study889,rtol=0.,atol=2.e-13)
        path = folder/(s+'.npy')
        with path.open('xb') as f:
            np.save(f,panel)
        files[s] = inputs.sha(path)
        sites[s] = prior.assess(panel,labels,groups,index)
        print(s,sites[s]['full']['percent'],sites[s]['full']['winner'],flush=True)
    report = dict(study=894,previous=PREV,pairs=PAIRS,methods=names+model.METHODS,labels=labels,
                  competitions=groups,sites=sites,files=files,decision=decision(sites),
                  interaction=decision(sites,('transfer894/no_basis',)),scorer=inputs.sha(Path(__file__)))
    dest = folder/'comparisons.json.gz'
    with dest.open('xb') as out:
        out.write(gzip.compress(json.dumps(report,allow_nan=False).encode(),mtime=0))
    print('Saved',inputs.sha(dest),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
