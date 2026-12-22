"""899. Couple the distribution of observable cell profiles to paired reference cells."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.distance import cdist
from scripts import systems_protein_cd8_inputs as inputs

PLAN = '619763dba1e184cbca7074ab02c77e6b4a772c91fa47e5882208afc7b8676b3a'
MODES = ('balanced','local','rotated')
SITES = inputs.SITES
check = inputs.check


def balance(k):
    """Scale columns to equal supply while keeping every row a distribution."""
    n,m = k.shape
    check((k>0).all() and np.isfinite(k).all(),'Invalid matching kernel')
    v = np.ones(m)
    for it in range(1200):
        u = 1./(k@v)
        used = v*(k.T@u)
        if abs(used-n/m).max()<2.e-11:
            break
        v *= (n/m)/used
        v /= v.max()
    plan = k*v[None,:]
    plan /= plan.sum(1,keepdims=True)
    gap = max(abs(plan.sum(0)-n/m).max(),abs(plan.sum(1)-1.).max())
    check(gap<1.e-9,'Transport did not converge')
    return plan,float(gap)


def coordinates(x,q):
    both = np.vstack([x,q])
    log = np.log1p(both.astype(float))
    z = ((log-log.mean(0))/log.std(0).clip(.15)).clip(-3.,3.)
    rank = (inputs.ranks(both)-.5)*np.sqrt(12.)
    return np.column_stack([rank,z])


def person(x,q,y):
    check(x.shape==(128,6) and y.shape==(128,) and q.shape[1]==6,'Reference shape')
    z = coordinates(x,q)
    a,b = z[:128],z[128:]
    r = inputs.ranks(y)
    signals = np.column_stack([r,r*r,y==0,np.log1p(y),r[:,None]<=np.arange(1,8)/8])
    shifted = np.roll(signals,1,axis=0)
    packet = {key:[] for key in MODES}
    widths = []
    error = imbalance = 0.
    for marker in (np.ones(6),np.array([2.,1.,1.,1.,1.,2.])):
        scale = np.sqrt(np.tile(marker,2)/(2.*marker.sum()))
        dist = cdist(b*scale,a*scale,'sqeuclidean')
        for temperature in (.24,.70):
            k = np.exp(-(dist-dist.min(1,keepdims=True))/temperature)
            w,gap = balance(k)
            local = k/k.sum(1,keepdims=True)
            error = max(error,gap)
            imbalance = max(imbalance,float(np.max(abs(local.mean(0)*len(x)-1.))))
            widths.append([float(np.mean(1./(p*p).sum(1))) for p in (w,local)])
            for key,weights,target in [('balanced',w,signals),('local',local,signals),('rotated',w,shifted)]:
                mean = weights@target
                if key!='local':
                    np.testing.assert_allclose(mean.mean(0),target.mean(0),atol=1.e-10,rtol=0.)
                mean[:,1] = np.sqrt(np.maximum(mean[:,1]-mean[:,0]**2,0.))
                summary = np.column_stack([mean,(weights*weights).sum(1),weights@a-b])
                packet[key].append(summary)
    return {k:np.column_stack(v) for k,v in packet.items()},dict(
        gap=error,max_imbalance=imbalance,effective=widths)


def issue(root):
    table = {row[66:]:row[:64] for row in (root/'program.sha256').read_text().splitlines()}
    check(__debug__ and table['docs/systems_cd4_transport_plan.md']==PLAN and
          all(inputs.sha(inputs.REPO/k)==s==inputs.sha(root/'repo'/k) for k,s in table.items()),'Source changed')
    panels = {}
    for site in SITES:
        x,y,q,ids,ends,_,ref = inputs.cohort(site)
        packets,diagnostics = [],[]
        for i,cell in enumerate(q):
            out,summary = person(x[i],cell,y[i])
            if not i:
                # A second computation uses the reverse reference and query sequences.
                other,_ = person(x[i,::-1],cell[::-1],y[i,::-1])
                for mode in ('balanced','local'):
                    np.testing.assert_allclose(out[mode],other[mode][::-1],rtol=0.,atol=1.e-9)
            packets.append(out)
            diagnostics.append(summary)
        values = {k:np.concatenate([v[k] for v in packets]) for k in MODES}
        check(all(len(z)==ends[-1] and np.isfinite(z).all() for z in values.values()),'Invalid maps')
        dest = root/(site+'.npz')
        with dest.open('xb') as f:
            np.savez(f,ids=ids,ends=ends,ref=ref,**values)
        panels[site] = dict(file=inputs.sha(dest),people=len(x),queries=len(ids),diagnostics=diagnostics)
        print(site,len(ids),max(z['gap'] for z in diagnostics),flush=True)
    record = dict(plan=PLAN,study=899,program=inputs.sha(root/'program.sha256'),sites=panels)
    print(inputs.write(root/'issued.json',record),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]))
