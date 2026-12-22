"""Descriptive decomposition after 1076 scoring. No new fits or predictions."""
from pathlib import Path
import sys
import numpy as np
from scripts.protein1076_score import ISSUE,m,prior,pool
from scripts import systems_protein_shared_rank_verify as audit


def moments(graph,calibrated,source_delta,target):
    delta = calibrated-graph
    error = target-graph
    return np.array([np.mean(z) for z in (error**2,delta**2,source_delta**2,delta*source_delta,
                                          2*delta*error)])


def describe(stats):
    base,cost,size,align,linear = stats
    return dict(graph_mse=base,calibrated_mse=base+cost-linear,source_rms=np.sqrt(size),
                correction_rms=np.sqrt(cost),cosine=align/np.sqrt(cost*size),
                linear_pct=100*linear/base,cost_pct=100*cost/base,gain_pct=100*(linear-cost)/base)


def run(root):
    proof = m.read(m.checked(root/'issued.json',ISSUE))
    old = m.read(m.checked(m.graph.base.ROOT/'issued.json',m.graph.base.PARENT))
    initial = m.read(m.checked(m.graph.base.ROOT/'profiles/issued.json',old['profiles']))
    base = m.read(m.checked(pool.PREVIOUS/'issued.json',pool.ISSUE))
    check = '8b658bf634b6012722361963dd77f0fafa0ab57bcbe66647866fd18bbdec3a45'
    scores = pool.load_record(root/'scores/summary.json.gz',check)
    reader = m.bank.base.reader()
    sites = m.bank.source.site_map()
    groups = {}
    for j,key in enumerate(('all','old','cite','displaced')):
        rows,means,slopes = {},[],[]
        for i in range(3):
            name = f'fit{i}.npz'
            with np.load(m.checked(root/name,proof['files'][name])) as f:
                slopes.append(f['weights'][j,:,18:].tolist())
        for s,people in sites.items():
            name = s+'.npz'
            with np.load(m.checked(root/name,proof['files'][name])) as f:
                ends,pred = f['ends'],f['pred']
            with np.load(m.checked(pool.PREVIOUS/name,base['files'][name])) as f:
                g = f['pred'][0]
                np.testing.assert_array_equal(ends,f['ends'])
            with np.load(m.checked(m.graph.base.ROOT/'profiles'/name,initial['files'][name])) as f:
                ref = f['pred'][:3].mean(0)
                np.testing.assert_array_equal(ends,f['ends'])
            block = []
            lo = 0
            for person,hi in zip(people,ends,strict=True):
                y = audit.ranks(reader(s,person))
                block.append(moments(g[lo:hi],pred[j,lo:hi],pred[j+6,lo:hi]-ref[lo:hi],y))
                lo = hi
            means.append(np.mean(block,axis=0))
            rows[s] = describe(means[-1])
            actual = scores['sites'][s]
            audit.near(rows[s]['graph_mse'],actual['graph1070']['rival'])
            audit.near(rows[s]['calibrated_mse'],actual['previous/'+m.NAMES[j]]['loss'])
        groups[key] = dict(sites=rows,pooled=describe(np.mean(means,0)),slopes=slopes)
    print(prior.write(root/'diagnostic.json',dict(study=1076,posthoc=True,scores=check,groups=groups)))


if __name__=='__main__':
    run(Path(sys.argv[1]))
