"""Identify methods with lower point error in every cohort, after the 1073 analysis."""
from pathlib import Path
import sys
import json
import numpy as np


def comparisons(points,index):
    delta = points-points[:,[index]]
    return np.flatnonzero(delta.max(0)<0.),np.flatnonzero(delta.min(0)>0.)


def check(root):
    from scripts import protein1073_score as score
    pin = '7b7ea7bb968ac11dbf526651156212570e45772fe3ccb917cfe0dcea9156c3b2'
    previous = json.loads(score.prior.checked(root/'summary.json',pin).read_text())
    labels,index,public,blocks = score.losses()
    points = np.stack([np.mean(x,0) for x in blocks])
    better,worse = comparisons(points,index)
    assert previous['loses_everywhere']==len(better)
    assert previous['beats_everywhere']==len(worse)
    # Check the classification independently by intersecting sets of site-level wins.
    keep = set(range(len(labels)))
    for row in points:
        keep &= set(np.nonzero(row<row[index])[0])
    assert sorted(keep)==list(better)
    contrasts = {}
    for j in better:
        sites = {}
        for i,(site,x) in enumerate(zip(score.prior.SITES,blocks,strict=True)):
            n = len(x)
            rng = np.random.default_rng([866,i,65536])
            w = rng.multinomial(n,[1/n]*n,65536)/n
            p = x[:,[index,j]]
            pair = w@p
            g = 100.*(1.-pair[:,1]/pair[:,0])
            omit = p.sum(0)-p
            sites[site] = dict(gain_over_graph=100.*(1.-points[i,j]/points[i,index]),
                               interval=np.quantile(g,[.0125,.9875]).tolist(),
                               worst_leave_one_out=min(100.*(1.-omit[:,1]/omit[:,0])))
        contrasts[labels[j]] = sites
        print(labels[j],sites,flush=True)
    score.prior.write(root/'dominance.json',dict(study=1073,source=pin,
                      descriptive_only=True,alternatives=contrasts))


if __name__=='__main__':
    check(Path(sys.argv[1]))
