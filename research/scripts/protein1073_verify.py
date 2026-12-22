"""Audit shared competition with separately summed contrasts and explicit site weights."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import protein1073_score as score

LOCK = '9bec093bfaa25d227a3d826ee77498db2f5926b3614fbaa2d5a9c2cc541b65e6'


def design(n,draws=16384):
    identity = np.eye(6)
    person = np.repeat(identity,n,axis=1)/np.asarray(n)[:,None]
    point = person.mean(0)
    leave = []
    for i,s in enumerate(np.repeat(np.arange(6),n)):
        adjusted = person.copy()
        adjusted[s,i] = 0.
        adjusted[s] /= adjusted[s].sum()
        leave.append(adjusted.mean(0))
    single = [np.delete(person,j,axis=0).mean(0) for j in range(6)]
    pairs = [np.delete(person,[2*j,2*j+1],axis=0).mean(0) for j in range(3)]
    stream = np.random.default_rng(1073)
    sample = np.hstack([stream.multinomial(m,np.ones(m)/m,size=draws)/m for m in n])/6
    ordered = np.unravel_index(np.arange(6**6),[6]*6)
    exact = identity[np.column_stack(ordered)].mean(1)
    return np.vstack([point,leave,single,pairs,sample]),exact


def minima(w,x,width=1024):
    # Work in differences relative to a fixed column. Iterate over rows before columns.
    shift = x[:,0]
    out = np.empty(len(w))
    for i in range(0,len(w),2048):
        batch = w[i:i+2048]
        lower = np.zeros(len(batch))
        for j in range(0,x.shape[1],width):
            relative = x[:,j:j+width]-shift[:,None]
            lower = np.minimum(lower,(relative.T@batch.T).min(0))
        out[i:i+len(batch)] = lower+batch@shift
    return out


def review_winners(w,x,ids,actual):
    recovered = np.einsum('ij,ij->i',w,x[:,ids].T)
    np.testing.assert_allclose(recovered,actual,atol=2.e-13,rtol=0.)


def verify(root,pin):
    score.fit.old.net.frozen(root,'score',LOCK)
    r = json.loads(score.prior.checked(root/'summary.json',pin).read_text())
    assert r['source']==score.SOURCE and r['lock']==LOCK and r['plan']==score.PLAN
    labels,idx,public,blocks = score.losses()
    all_ids = np.arange(len(labels))
    allowed = set(score.prior.PUBLIC+score.prior.CONVENTIONAL)
    recomputed = [j for j,k in enumerate(labels) if set(k.split(':')[-1].split('+'))<=allowed]
    np.testing.assert_array_equal(public,recomputed)
    groups = dict(nominee=[idx],public=public,**{k:[labels.index(k)] for k in score.FIXED},
                  shared=all_ids[all_ids!=idx])
    n = list(map(len,blocks))
    w,site = design(n)
    x = np.concatenate(blocks)
    m = np.stack([np.sum(b,axis=0)/len(b) for b in blocks])
    average = m.mean(0)
    assert r['rank']==1+np.sum(average<average[idx])
    assert r['beats_everywhere']==np.sum(np.min(m-m[:,[idx]],axis=0)>0.)
    assert r['loses_everywhere']==np.sum(np.max(m-m[:,[idx]],axis=0)<0.)
    assert r['people']==len(x) and r['alternatives']==len(labels)-1
    assert abs(r['loss']-average[idx])<1.e-14
    u,rev = np.unique(site,axis=0,return_inverse=True)
    gaps = {}
    with np.load(score.prior.checked(root/'replicates.npz',r['replicates'])) as f:
        for k,ids in groups.items():
            selected = f['id_'+k]
            assert np.isin(selected,ids).all()
            review_winners(w,x,selected,f[k])
            individual = minima(w,x[:,ids])
            cohort = minima(u,m[:,ids])[rev]
            gap = max(abs(f[k]-individual).max(),abs(f['cohort_'+k]-cohort).max())
            assert gap<2.e-13
            gaps[k] = float(gap)
            print(k,gap,flush=True)
            if k=='nominee':
                reference,by_cohort = individual,cohort
                continue
            row = r['groups'][k]
            assert labels[selected[0]]==row['winner'] and abs(row['loss']-individual[0])<2.e-13
            g = 100.*(1.-reference/individual)
            s = 100.*(1.-by_cohort/cohort)
            check = [g[0],min(g[1:141]),*g[141:150],*np.percentile(g[150:],[1.25,98.75]),
                     *np.percentile(s,[1.25,98.75])]
            saved = [row['gain_pct'],row['worst_person'],*row['site_omissions'],*row['pair_omissions'],
                     *row['person_interval'],*row['cohort_interval']]
            np.testing.assert_allclose(check,saved,rtol=0.,atol=2.e-10)
    print(score.prior.write(root/'verification.json',dict(study=1073,source=pin,gaps=gaps)))


if __name__=='__main__':
    verify(Path(sys.argv[1]),sys.argv[2])
