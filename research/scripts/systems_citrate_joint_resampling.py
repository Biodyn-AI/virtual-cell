"""Study 879. Compute the best previous forecast separately for every paired draw."""
from itertools import combinations_with_replacement
from math import factorial
from pathlib import Path
import json
import sys
import numpy as np
import torch

from scripts import systems_citrate_joint_parent as prior
from scripts.systems_citrate_joint_parent import digest, require

PLAN = '9e105183f37f2448404d30abca816dc42525434afda0be17b3c15f2babd40f2c'
PROTO = 'docs/repeat_systems_citrate_joint_test_plan.md'
DRAWS = (16384,65536)


def schedule(n):
    """Point, omissions, two nested donor schedules and exact eight-person support."""
    rng = np.random.default_rng(286)
    samples = rng.multinomial(n,np.full(n,1./n),DRAWS[-1])
    shorter = np.random.default_rng(286).multinomial(n,np.full(n,1./n),DRAWS[0])
    np.testing.assert_equal(samples[:DRAWS[0]],shorter)
    blocks = [np.full((1,n),1./n),(1.-np.eye(n))/(n-1),samples/n]
    freq = np.empty(0,dtype=np.int64)
    if n==8:
        counts = np.array([np.bincount(v,minlength=n) for v in combinations_with_replacement(range(n),n)])
        freq = factorial(n)//np.prod(np.array([factorial(k) for k in range(n+1)])[counts],axis=1)
        require(len(freq)==6435 and freq.sum()==n**n,'Incorrect exact distribution')
        blocks.append(counts/n)
    return np.vstack(blocks),freq


def best(loss,weights,replay=False):
    """Exhaustive double precision enumeration. Bound RAM independently of field size."""
    if (loss.ndim!=2 or len(loss)!=weights.shape[1] or loss.shape[1]==0
            or not np.isfinite(loss).all() or loss.min()<0.):
        raise ValueError('Invalid donor losses')
    w = torch.as_tensor(weights,dtype=torch.float64)
    matrix = torch.as_tensor(loss,dtype=torch.float64)
    scores = torch.full((len(w),),float('inf'),dtype=torch.float64)
    if replay:
        # Change donor order, operand order, block boundaries and reduction order.
        transposed = matrix.T.flip(1).contiguous()
        samples = w.flip(1).T.contiguous()
        for row in range(0,len(w),384):
            part = samples[:,row:row+384].contiguous()
            best_row = scores[row:row+384]
            for competitors in transposed.split(320):
                torch.minimum(best_row,(competitors@part).amin(0),out=best_row)
    else:
        for competitors in matrix.split(256,dim=1):
            block = competitors.contiguous()
            for row in range(0,len(w),512):
                here = scores[row:row+512]
                torch.minimum(here,(w[row:row+512]@block).amin(1),out=here)
    return scores.numpy()


def run(dest,pin):
    torch.set_num_threads(1)
    history = dest/'history.json'
    require(digest(history)==pin and digest(prior.REPO/PROTO)==PLAN,'Unexpected inputs')
    record = json.loads(history.read_bytes())
    require(record['parent']==prior.RELEASE and record['code']==digest(Path(prior.__file__)),'Invalid prior')
    saved = {}
    for site in prior.SITES:
        info = record['sites'][site]
        packet = dest/(site+'_prior.npz')
        require(digest(packet)==info['file'],'Damaged loss file')
        weights,freq = schedule(info['people'])
        with np.load(packet) as f:
            loss = f['loss']
        require(loss.shape==(info['people'],prior.COUNTS[site]),'Incomplete field')
        print('Replay',site,loss.shape,flush=True)
        lowest = best(loss,weights)
        check = best(loss,weights,True)
        gap = np.max(abs(lowest-check))
        require(gap<1.e-12,'Disagreement in complete replay')
        del loss
        path = dest/(site+'_min.npz')
        with path.open('xb') as f:
            np.savez(f,values=lowest,weights=weights,frequency=freq)
        saved[site] = dict(file=digest(path),gap=gap,point=lowest[0])
        print(site,saved[site],flush=True)
    file = dest/'resampling.json'
    with file.open('x') as out:
        json.dump(dict(plan=PLAN,history=pin,code=digest(Path(__file__)),sites=saved),out,indent=2)
    print('Saved',digest(file),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),sys.argv[2])
