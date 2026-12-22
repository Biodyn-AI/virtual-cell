"""937. Combine 936 necessary inequalities over both members of each pair."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np

from scripts import systems_cd4_affine as single
from scripts.systems_cd4_affine import base


PLAN = '9b936f90a785f1fbc3d04e6f52799fc2a6bb86f35de6d24b17a1fbb6e3cba974'
MODES = ('raw','rescaled','fixed')


def trim(lines,order,k):
    """Arrange the draw axis contiguously for all four independent partitions."""
    by_column = np.ascontiguousarray(lines[order].transpose(1,2,0))
    rows = []
    for fraction in (1,2,4,8):
        x = by_column[:,:,:len(order)//fraction]
        subtract = np.partition(x,-k,axis=2)[:,:,-k:].clip(0.)
        rows.append((x.sum(2)-subtract.sum(2))/x.shape[2])
    return np.stack(rows)


def combine(first,second,fixed):
    stack = np.concatenate([first,second])
    if fixed:
        _,mass = base.separate(stack.sum(1))
    else:
        _,mass = single.separate(stack)
    combined = np.einsum('i,ijk->jk',mass,stack)
    slack = float(combined.sum(0).min() if fixed else combined.min(1).sum())
    return dict(mass=mass.tolist(),site_mass=[float(mass[:len(first)].sum()),float(mass[len(first):].sum())],
                slack=slack,excluded=slack>base.FLOOR)


def recheck(first,second,proof,fixed):
    """Check arbitrary reported masses on independently reconstructed support rows."""
    mass = np.asarray(proof['mass'],dtype=np.longdouble)
    base.require(len(mass)==len(first)+len(second) and mass.min()>=0 and abs(mass.sum()-1)<1.e-12,
                 'Invalid dual weights')
    mass /= mass.sum()
    np.testing.assert_allclose(proof['site_mass'],[mass[:len(first)].sum(),mass[len(first):].sum()],
                               rtol=0.,atol=1.e-12)
    total = sum(v*row.astype(np.longdouble) for v,row in zip(mass,[*first,*second],strict=True))
    slack = float(min(total[0]+total[1]) if fixed else min(total[0])+min(total[1]))
    base.require(abs(slack-proof['slack'])<1.e-10 and proof['excluded']==(slack>base.FLOOR),
                 'Dual slack or classification mismatch')
    return slack


def recover(source,root):
    base.checked(Path('docs/systems_cd4_paired_limit_plan.md'),PLAN)
    folder = root.parent/'2026-12-19-systems-cd4-marginal-score/scores'
    with gzip.open(base.checked(folder/'comparisons.json.gz',single.SCORE)) as f:
        scores = json.load(f)
    base.require(source['scores']==single.SCORE and source['issued']==single.ISSUE and
                 source['plan']==single.PLAN and source['study']==936,'Changed source')
    matrices = {}
    for j,site in enumerate(base.SITES):
        profile = base.profile(folder,scores,j)
        details = source['sites'][site]
        z = np.asarray(details['zeros'])
        rescaled = (z-z.min())/np.ptp(z) if np.ptp(z) else z*0.
        for size in (16384,65536):
            gram,draws,rival = base.schedule(profile,j,size,scores['sites'][site]['full'])
            for mode,rate in [('raw',z),('rescaled',rescaled)]:
                key = f'{site}_{size}_{mode}'
                slot = details['slots'][str(size)][mode]
                orders = np.load(base.checked(root.parent/'2026-12-19-systems-cd4-affine'/(key+'.npy'),
                                              slot['orders']))
                rows = []
                for anchor,order in zip(slot['anchors'],orders,strict=True):
                    lines,excess = single.support(gram,draws,rival,rate,np.asarray(anchor))
                    base.require(np.max(np.diff(excess[order]))<1.e-12,'Invalid support ordering')
                    rows.append(trim(lines,order,base.failures(size)))
                    del lines
                matrices[key] = np.concatenate(rows)
        print('Rebuilt',site,flush=True)
    return matrices


def rows_for(bank,site,size,mode):
    if mode=='fixed':
        return np.concatenate([bank[f'{site}_{size}_{key}'] for key in ('raw','rescaled')])
    return bank[f'{site}_{size}_{mode}']


def cases(bank):
    for i in range(0,6,2):
        a,b = base.SITES[i:i+2]
        for size in (16384,65536):
            for mode in MODES:
                yield f'{a}_{b}_{size}_{mode}',(rows_for(bank,a,size,mode),
                                                 rows_for(bank,b,size,mode),mode=='fixed')


def run(root,pin):
    previous = root.parent/'2026-12-19-systems-cd4-affine'
    source = json.loads(base.checked(previous/'certificates.json',pin).read_bytes())
    bank = recover(source,root)
    path = root/'support.npz'
    with path.open('xb') as f:
        np.savez(f,**bank)
    output = {key:combine(*args) for key,args in cases(bank)}
    for key,item in output.items():
        print(key,item['slack'],item['excluded'])
    receipt = dict(study=937,plan=PLAN,code=base.sha(Path(__file__)),certificates=pin,
                   support=base.sha(path),decisions=output)
    print(base.write(root/'joint.json',receipt),flush=True)


def check(root,pin,rows_pin):
    outcome = json.loads(base.checked(root/'joint.json',pin).read_bytes())
    base.require(outcome['plan']==PLAN and outcome['code']==base.sha(Path(__file__)),'Changed code')
    other = root.parent/'2026-12-19-systems-cd4-affine/rows.npz'
    with np.load(base.checked(other,rows_pin)) as f:
        independent = {k:f[k].reshape(len(f[k]),2,183) for k in f.files}
    delta = {}
    with np.load(base.checked(root/'support.npz',outcome['support'])) as f:
        base.require(set(f.files)==set(independent) and len(f.files)==24,'Support groups')
        for k,r in independent.items():
            np.testing.assert_allclose(r,f[k],rtol=0.,atol=1.e-10)
            delta[k] = float(abs(r-f[k]).max())
    recomputed = {name:recheck(left,right,outcome['decisions'][name],fixed)
                  for name,(left,right,fixed) in cases(independent)}
    base.require(len(recomputed)==len(outcome['decisions'])==18,'Decision groups')
    print(base.write(root/'review.json',dict(study=937,report=pin,independent=rows_pin,
                                             errors=delta,slacks=recomputed)),flush=True)


if __name__=='__main__':
    if len(sys.argv)==3:
        run(Path(sys.argv[1]),sys.argv[2])
    else:
        check(Path(sys.argv[1]),*sys.argv[2:])
