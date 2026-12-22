"""936. Necessary tests for detection-dependent mixtures using scored errors only."""
import gzip
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from scripts import systems_cd4_certify as base


PLAN = 'ef824861c8f2249524a8809ccdcd290c78a9eb46691eee2227b6867cad1d7c0a'
SCORE = 'c43a47fd78f3d119d86adf1416032c1092f7071109069e166cec21c9359b6666'
ISSUE = '56077c07d697652c3c2ba812ddf130689a3e97374108c9e51e09916ee11344bd'


def initial(gram,z):
    """Move mass between two forecasts in one simplex at a time to find an anchor."""
    n = gram.shape[1]
    factors = np.stack([1.-z,z])
    q = np.einsum('ip,jp,pab->iajb',factors,factors,gram).reshape(2*n,2*n)/len(z)
    best = np.diag(gram.mean(0)).argmin()
    pair = np.eye(n)[[best,best]]
    gradient = (q@pair.ravel()).reshape(2,n)
    for _ in range(5000):
        high = np.where(pair>0.,gradient,-np.inf).argmax(1)
        low = gradient.argmin(1)
        gap = gradient[[0,1],high]-gradient[[0,1],low]
        side = gap.argmax()
        if gap[side]<1.e-10:
            break
        a,b = high[side],low[side]
        i,j = side*n+a,side*n+b
        move = min(pair[side,a],gap[side]/max(q[i,i]+q[j,j]-2*q[i,j],1.e-16))
        pair[side,a] -= move
        pair[side,b] += move
        gradient += move*(q[j]-q[i]).reshape(2,n)
    return np.stack([base.simplex(v) for v in pair])


def support(gram,draws,rival,z,anchor):
    factors = np.column_stack([1.-z,z])
    w = factors@anchor
    slope = (gram@w[:,:,None])[:,:,0]
    excess = draws@np.sum(w*slope,axis=1)-rival
    # Subtract each block's anchor projection before adding half the excess.
    lines = 2*factors[:,:,None]*slope[:,None,:]
    lines -= np.sum(lines*anchor,axis=2,keepdims=True)
    affine = draws@lines.reshape(len(z),-1)
    affine += .5*(excess-base.PAD)[:,None]
    return affine.reshape(len(draws),2,-1),excess


def separate(rows):
    size,_,n = rows.shape
    # One equality for each endpoint. The dual gives a distribution over rows.
    equalities = np.zeros((2,2*n+1))
    equalities[0,:n] = equalities[1,n:2*n] = 1.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore','Unrecognized options detected.*threads',OptimizeWarning)
        fit = linprog(np.r_[np.zeros(2*n),1.],
                      np.column_stack([1.e4*rows.reshape(size,-1),-np.ones(size)]),np.zeros(size),
                      equalities,np.ones(2),bounds=[(0,None)]*(2*n)+[(None,None)],
                      method='highs',options={'threads':1})
    base.require(fit.success,fit.message)
    endpoints = np.stack([base.simplex(v) for v in fit.x[:-1].reshape(2,n)])
    return endpoints,base.simplex(-fit.ineqlin.marginals)


def search(gram,draws,rival,z,rounds=16):
    anchor = initial(gram,z)
    size = len(draws)
    k = base.failures(size)
    rows,orders,anchors = [],[],[]
    for _ in range(rounds):
        anchors.append(anchor.tolist())
        lines,excess = support(gram,draws,rival,z,anchor)
        order = np.argsort(-excess,kind='stable')
        orders.append(order)
        for frac in [1,2,4,8]:
            part = lines[order[:size//frac]]
            rows.append(base.trimmed(part,k))
        del part,lines
        matrix = np.stack(rows)
        candidate,mass = separate(matrix)
        combined = np.einsum('i,ijk->jk',mass,matrix)
        slack = float(combined.min(1).sum())
        if slack>base.FLOOR:
            break
        # The LP need not converge. Only the recorded supporting rows matter.
        anchor = .6*anchor+.4*candidate
    return dict(anchors=anchors,mass=mass.tolist(),slack=slack,excluded=slack>base.FLOOR),np.int32(orders)


def run(root):
    base.checked(Path('docs/systems_cd4_affine_plan.md'),PLAN)
    folder = root.parent/'2026-12-19-systems-cd4-marginal-score/scores'
    source = folder.parent.parent/'2026-12-19-systems-cd4-marginal'
    with gzip.open(base.checked(folder/'comparisons.json.gz',SCORE)) as f:
        record = json.load(f)
    rates = json.loads(base.checked(source/'issued.json',ISSUE).read_bytes())
    base.require(record['study']==931 and record['issued']==ISSUE and list(record['sites'])==base.SITES
                 and len(record['methods'])==183 and len(record['labels'])==50142,'Unexpected scores')
    sites = {}
    for j,site in enumerate(base.SITES):
        profile = base.profile(folder,record,j)
        name = site+'.npz'
        with np.load(base.checked(source/name,rates['files'][name])) as f:
            z = 1.-f['rates'][:,0]/128.
        base.require(len(z)==base.PEOPLE[j] and np.all((z>=0.)&(z<=1.)),'Unexpected rate')
        scaled = (z-z.min())/np.ptp(z) if np.ptp(z) else z*0.
        slots = {}
        for count in (16384,65536):
            gram,draws,rival = base.schedule(profile,j,count,record['sites'][site]['full'])
            values = {}
            for mode,frequency in [('raw',z),('rescaled',scaled)]:
                report,ordering = search(gram,draws,rival,frequency)
                path = root/f'{site}_{count}_{mode}.npy'
                with path.open('xb') as f:
                    np.save(f,ordering)
                report['orders'] = base.sha(path)
                values[mode] = report
                print(site,count,mode,len(ordering),report['slack'],report['excluded'],flush=True)
            slots[str(count)] = values
        sites[site] = dict(slots=slots,zeros=z.tolist(),summary=profile[2])
    report = dict(study=936,scores=SCORE,issued=ISSUE,plan=PLAN,sites=sites,
                  code=base.sha(Path(__file__)),support=base.sha(Path(base.__file__)))
    print(base.write(root/'certificates.json',report),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
