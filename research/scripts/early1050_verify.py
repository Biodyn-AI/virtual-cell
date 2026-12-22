"""1050. Reconstruct the biochemical filter, controls and each chromosome comparison."""
import csv
from itertools import combinations
from pathlib import Path
import sys
import json
import numpy as np
from scipy.integrate import solve_ivp

from scripts import early1050_score as score
from scripts.early1050_score import old,pulse

LOCK = '3a08004ba8f20a55e35af0c41b3d85e1b2c2b7c47d7cc6c66350b70d834b4004'


def replay(t,erk,peak,size,flag,half,base):
    """Evolve two successive internal pools, induced message and translation explicitly."""
    height = np.minimum(3.,np.where(flag,.3,.055)*size)
    ix = np.random.default_rng(1050).permutation(len(peak))
    rate = 2./np.stack([peak,peak,np.full_like(peak,np.median(peak)),peak[ix],peak])
    amount = np.exp2(np.stack([height,height,height,height[ix],np.minimum(3.,size*.055)]))-1.
    beta = np.log(2.)/half
    n = len(peak)
    def derivative(clock,state):
        a,b,m,z = state[:-n].reshape(4,5,n)
        stack = np.stack([-rate*a,rate*(a-b),rate*(b-m),beta*(m-z)])
        empirical = np.exp2(height*(clock/peak)**2*np.exp(2.-2*clock/peak))-1.
        return np.r_[stack.ravel(),beta*(empirical-state[-n:])]
    state = np.zeros(21*n)
    u = state[:5*n].reshape(5,n)
    u[1] = amount[1]*np.exp(2.)/2.
    path = [state.copy()]
    for lo,hi,jump in zip(t[:-1],t[1:],np.maximum(0.,np.diff(erk)),strict=True):
        middle = (lo+hi)/2
        for start,end in ((lo,middle),(middle,hi)):
            if start==middle:
                state[:5*n].reshape(5,n)[[0,2,3,4]] += jump*amount[[0,2,3,4]]*np.exp(2.)/2.
            solved = solve_ivp(derivative,(start,end),state,method='DOP853',atol=2.e-12,rtol=2.e-11)
            assert solved.success
            state = solved.y[:,-1].copy()
        path.append(state)
    path = np.stack(path)
    lin = path[:,:-n].reshape(len(t),4,5,n)[:,2:].transpose(2,1,0,3)
    empirical = np.stack([np.exp2(height*(t[:,None]/peak)**2*np.exp(2.-2*t[:,None]/peak))-1.,path[:,-n:]])
    all_changes = np.stack([*lin,.5*lin[0],2*lin[0],empirical,empirical])
    starts = np.repeat(base[None],9,axis=0)
    starts[-1] = 0.
    return np.log2(np.exp2(starts)+all_changes)


def minima(values,counts,w,groups):
    flat = values.reshape(-1,values.shape[-1])
    points = w[0]@flat
    kept = {}
    for key,ids in groups.items():
        best = ids[points[ids].argmin()]
        floor = np.zeros(len(ids))
        for table,sizes in zip(values,counts,strict=True):
            present = sizes>0
            mean = table[present]/sizes[present,None]
            floor += (mean[:,ids]-mean[:,[best]]).min(0)
        kept[key] = ids[floor<=1.e-10]
    return old.minima(flat,w,kept)


def review_rows(values,counts,groups,names,rows):
    w = old.draws(counts,16384,637)
    flat = values.reshape(-1,values.shape[-1])
    own = w@flat[:,0]
    points = w[0]@flat
    rivals = minima(values,counts,w,groups)
    fixed = {rows[k]['winner'] for k in groups}|set(pulse.NAMES[1:])
    assert set(rows)==set(groups)|fixed and len(rows)==len(groups)+len(fixed)
    gap = 0.
    for key,row in rows.items():
        assert row['model']=='1050.erk' and row['draws']==16384
        if key in groups:
            assert row['rivals']==len(groups[key])
            j = names.index(row['winner'])
            assert j in groups[key] and abs(points[j]-points[groups[key]].min())<1.e-12
            other = rivals[key]
        else:
            assert row['rivals']==1 and row['winner']==key
            other = w@flat[:,names.index(key)]
        delta = other-own
        pct = 100.*delta/other
        gap = max(gap,old.near([own[0],other[0],delta[0],pct[0]],
                              [row[k] for k in ('loss','rival_loss','gain','gain_pct')]))
        gap = max(gap,old.near(delta[1:-16384],row['omissions']))
        for suffix,arr in (('',delta),('_pct',pct)):
            saved = [row[side+suffix+'_'+width] for width in ('95','97_5','98_75') for side in ('lower','upper')]
            gap = max(gap,old.near(old.quantiles(arr[-16384:]),saved))
    return gap


def check_forecasts(root,meta,minutes,base):
    with np.load(root/'predictions.npz') as f:
        ids = f['index']
        with (root/'public/direct.csv').open() as source:
            rows = list(csv.DictReader(source))
        matched = np.isin(meta['ensembl'],[r['ensid'] for r in rows])
        np.testing.assert_array_equal(np.flatnonzero(matched),ids)
        params = []
        for g in meta['ensembl'][ids]:
            cells = [r for r in rows if r['ensid']==g]
            samples = sorted({r['dataset'] for r in cells})
            x = [np.median([float(c['tp']) for c in cells if c['dataset']==s]) for s in samples]
            z = [np.median([np.log1p(float(c['FC_expression1']))/np.log(2.) for c in cells
                            if c['dataset']==s]) for s in samples]
            params.append((np.median(x),np.median(z),cells[0]['is_IEG']=='TRUE'))
        old.near(f['params'],np.array(params).T)
        half = np.nan_to_num(meta['protein_half_min'][ids],nan=1440.)
        old.near(half,f['half'])
        signal = pulse.background()[2]
        old.near(signal,f['erk'])
        replica = replay(minutes,signal,*np.array(params).T,half,base[:,:,ids])
        return old.near(replica,f['pred'],tol=2.e-8)


def groups_for(labels):
    controls = list(pulse.NAMES[1:])+['zero','1022.coupled']
    names = list(pulse.NAMES)
    pairs = []
    for a,b in combinations(range(len(controls)),2):
        if a<8:
            for pct in (25,50,75):
                pairs.append((a+1,b+1,pct/100.))
                names.append(f'{pct}%:{controls[a]}+{controls[b]}')
    assert len(names)==141
    old_names = labels+[f'{w}%:{a}+{b}' for a,b in combinations(labels,2) for w in (25,50,75)]
    permitted = set(labels[:87])|{k for k in labels if k.startswith(('731.','1022.'))}
    direct = [i+141 for i,k in enumerate(old_names) if all(
        v in permitted for v in k.split('%:',1)[-1].split('+'))]
    assert len(direct)==109+3*109*108//2
    names.extend(old_names)
    controls_idx = np.arange(1,141)
    return names,pairs,dict(unchanged=np.array([names.index('zero')]),parent=np.array([names.index('1022.coupled')]),
                            same_prior=controls_idx,prior_direct=np.array(direct),
                            combined=np.r_[controls_idx,direct],wider=np.arange(1,len(names)))


def verify(root,pin):
    if not __debug__:
        raise RuntimeError('Assertions required')
    pulse.lock(root,'score',LOCK)
    saved = old.read(root/'scores/summary.json.gz',pin)
    assert saved['lock']==LOCK and saved['issued']==score.ISSUE and saved['previous']==score.SCORES
    history,obs,_,minutes,ids,pred,base = score.inputs(root)
    with np.load(pulse.ATLAS) as f:
        meta = {k:f[k] for k in ('genes','chromosome','ensembl','protein_half_min','modeled')}
    gap = check_forecasts(root,meta,minutes,base)
    print('Kinetics',gap,flush=True)
    records = saved['panels']
    assert len(records)==22 and set(records)=={k for k in history['files'] if k.endswith(('_coding','_modeled'))}
    checks = {}
    lookup = {name:i for i,name in enumerate(meta['genes'])}
    for mi,kind in enumerate(('rna','protein')):
        names,pairs,group = groups_for(history['models'][kind])
        curves = np.repeat(base[mi][None],11,axis=0)
        curves[8:10] = 0.
        curves[:9,:,ids] = pred[:,mi]
        for key,rows in records.items():
            source,axis = key.rsplit('_',1)
            if source.endswith('protein')!=(kind=='protein'):
                continue
            info,counts,previous = old.packet(pulse.BASE/'scores'/key,history['files'][key])
            roster = info['genes_by_chromosome']
            new = np.load(pulse.check(root/'scores'/(key+'.npy'),saved['files'][key]))
            worst = 0.
            for j,series in enumerate(info['series']):
                symbols,times,measurements = obs[series]
                loc = [i for i,g in enumerate(symbols) if g in lookup and
                       (axis=='coding' or meta['modeled'][lookup[g]])]
                genes = np.array([lookup[symbols[i]] for i in loc])
                timeslots = np.searchsorted(minutes,times)
                np.testing.assert_array_equal(minutes[timeslots],times)
                chrom = meta['chromosome'][genes]
                for c,k in enumerate(roster):
                    select = chrom==k
                    y = measurements[loc][select]
                    q = curves[:,timeslots][:,:,genes[select]].transpose(0,2,1)
                    assert np.isfinite(y).sum()==counts[j,c]
                    scores = [np.nansum(abs(p-y)) for p in q[:9]]
                    scores.extend(np.nansum(abs(f*q[a]+(1-f)*q[b]-y)) for a,b,f in pairs)
                    worst = max(worst,old.near(scores,new[j,c],tol=2.e-8))
            full = np.concatenate([new,previous],axis=2)
            limit = review_rows(full,counts,group,names,rows)
            checks[key] = dict(chromosomes=len(roster),rows=len(rows),total_gap=worst,interval_gap=limit)
            print(key,worst,limit,flush=True)
            del full,previous
    success = all(min(records[k]['combined']['lower_97_5'],*records[k]['combined']['omissions'])>0
                  for k in score.PRIMARY)
    attribution = success and all(records[k][c]['lower_97_5']>0 for k in score.PRIMARY for c in
                                ['parent','1050.unit','1050.common','1050.shuffle','1050.curve','1050.standalone'])
    assert (success,attribution)==(saved['passed'],saved['attribution'])
    with pulse.check(root/'scores/comparisons.csv',saved['table']).open() as f:
        reader = csv.DictReader(f)
        for key,panel in records.items():
            for r in panel.values():
                row = next(reader)
                assert row.pop('panel')==key and float(row.pop('worst_omission'))==min(r['omissions'])
                assert row=={k:str(v) for k,v in r.items() if k not in ('retained','omissions')}
        assert next(reader,None) is None
    with (root/'verification.json').open('x') as out:
        json.dump(dict(gap=gap,score=pin,panels=checks),out,indent=2)


if __name__=='__main__':
    verify(Path(sys.argv[1]),sys.argv[2])
