"""Reproduce the existing competitors separately, with no access to 1076 fits or query labels."""
from pathlib import Path
import sys
import numpy as np
from scripts import protein1073_score as pool
from scripts.protein1073_score import prior,screen,old
from scripts import systems_protein_shared_rank_verify as audit

FIXED = ('graph1070','context1059','rehearse1048','coalitions1031','orderflow991')
DRAWS = (16384,65536)


def benchmark(panel,labels,i,sampled,rescan,sizes=DRAWS):
    n = len(panel)
    best,leave,_,draws = screen.old.ceiling.rivals(panel,i,sampled,sizes)
    w = {k:np.random.default_rng([866,i,k]).multinomial(n,[1/n]*n,k)/n for k in sizes}
    points,winner,omit,replayed = audit.pool(panel,labels,w,rescan)
    audit.near(points.min(),best)
    audit.near(leave,omit)
    for k in sizes:
        audit.near(draws[k],replayed[k])
    return dict(points=points,winner=winner,omit=leave,**{f'draw{k}':draws[k] for k in sizes})


def prepare(root):
    assert __debug__
    ref = pool.load_record(pool.PREVIOUS/'scores/summary.json.gz',pool.SOURCE)
    prior.checked(Path('results/protein1070_scores.json.gz'),pool.SOURCE)
    sites,_,banks,stress = old.authenticate(pool.PREVIOUS,pool.ISSUE,ref['assessment'])
    labels,_,groups = screen.old.fields(banks[0]['methods'])
    for item in (*banks[1:],ref):
        labels.extend(item['methods'])
    public = groups['public']
    allowed = set(prior.PUBLIC+prior.CONVENTIONAL)
    assert list(public)==[j for j,k in enumerate(labels) if set(k.split(':')[-1].split('+'))<=allowed]
    assert len(set(labels))==len(labels)==220550 and len(public)==590
    fast = prior.load_module(screen.old.source.old.ROOT/'fast.py',prior.FAST)
    folder = root/'field'
    folder.mkdir()
    files = {}
    for i,(site,people) in enumerate(sites.items()):
        name = site+'.npz'
        with np.load(prior.checked(pool.PREVIOUS/'scores'/name,ref['files'][name])) as f:
            panel = np.column_stack([old.past(site,banks),f['losses']])
        assert panel.shape==(len(people),len(labels)) and np.isfinite(panel).all()
        print(site,'loaded',flush=True)
        s = stress[site]
        saved = dict(people=list(people),fixed=panel[:,[labels.index(k) for k in FIXED]],
                     stress_winner=s['winner'],stress_best=s['best'],stress_omit=s['omitted'],
                     **{f'stress_draw{k}':s['draws'][k] for k in DRAWS})
        for group,x,names in [('previous',panel,labels),('public',panel[:,public],[labels[j] for j in public])]:
            stats = benchmark(x,names,i,fast.sampled,fast.rescan)
            saved.update({group+'_'+k:v for k,v in stats.items()})
        assert saved['previous_winner']==ref['sites'][site]['full']['winner']
        files[name] = old.fit.bank.save(folder/name,**saved)
        print(site,'verified',flush=True)
    print(prior.write(folder/'index.json',dict(parent=pool.SOURCE,files=files,fixed=FIXED,
                                              methods=220550,public=590)),flush=True)


if __name__=='__main__':
    prepare(Path(sys.argv[1]))
