"""1008. Verify exclusion, mask distances, and the eligibility decision separately."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from scripts import systems_growth_signal_verify as prev
from scripts.systems_growth_heterogeneity_verify import folds

v,parent,earlier = prev.v,prev.parent,prev.earlier
OUT = prev.OUT.with_name('2026-12-19-systems-growth-absence')
ISSUED = 'd167e633fdaa4429eb768ec002342a6a288f28051e017a8212ecfff01e66d9a4'


def distances(mask,fold,query):
    # Compress 59-bit indicators separately for each omitted line.
    frequencies = np.zeros((len(query),3,4))
    bits = np.array([i.bit_count() for i in range(256)],dtype=np.uint8)
    q,j = np.array(query).T
    for line in np.unique(j):
        ids = np.flatnonzero(j==line)
        block = np.delete(mask,line,axis=1)
        packed = np.packbits(block,axis=1)
        count = np.count_nonzero(block,axis=1)
        missing = ~mask[:,line]
        for start in range(0,len(ids),160):
            rows = ids[start:start+160]
            keys = q[rows]
            rotated = np.packbits(block[keys][:,np.r_[58,0:58]],axis=1)
            def hamming(pattern):
                return bits[np.bitwise_xor(pattern[:,None,:],packed[None])].sum(2)
            for k,d in enumerate((abs(count[keys,None]-count),hamming(packed[keys]),hamming(rotated))):
                keep = (fold[keys,None]!=fold)&(d<=12)
                mass = np.where(keep,1./np.exp(d/3.),0.)
                total = mass.sum(1)
                rate = (1.+mass[:,missing].sum(1))/(2.+total)
                normalized = mass/np.where(total>0.,total,1.)[:,None]
                concentration = (normalized**2).sum(1)
                ess = np.divide(1.,concentration,out=np.zeros(len(rows)),where=concentration>0.)
                frequencies[rows,k] = np.c_[rate,keep.sum(1),ess,(normalized*d).sum(1)]
    return frequencies


def validate(site,phase,path):
    masked = pd.read_pickle(v.original('nci_unmeasured_issued',site+'_masked.pkl')).set_index('center',drop=False)
    with np.load(v.original('nci_unmeasured_issued',phase+'/'+site+'_inputs.npz')) as x:
        source,q = masked.loc[x['training_ids']],masked.loc[x['ids']]
    code = folds(source,q)
    groups = {}
    assigned = {}
    lines = sorted(set(source.line))
    assert len(lines)==60
    def address(row):
        return row.pair,(row.dose_a,row.dose_b) if str(row.first)<=str(row.second) else (row.dose_b,row.dose_a)
    for record,k in zip(source.itertuples(),code[:len(source)],strict=True):
        key = address(record)
        groups.setdefault(key,set()).add(record.line)
        assert k==assigned.setdefault(key,k)
    keys = sorted(groups)
    index = {x:i for i,x in enumerate(keys)}
    bitset = np.array([[line in groups[key] for line in lines] for key in keys])
    registry = np.array([assigned[key] for key in keys])
    n,probes,dense = [],[],[]
    for i,record in enumerate(q.itertuples()):
        group = groups.get(address(record),set())
        assert record.line not in group
        n.append(len(group))
        if len(group)>=54:
            probes.append((index[address(record)],lines.index(record.line)))
            dense.append(i)
    levels = np.zeros((len(q),3,4))
    if dense:
        levels[dense] = distances(bitset,registry,probes)
    high = ((q.a1>110.)|(q.b1>110.)).to_numpy()
    valid = (levels[:,1,2]>=16.)&(levels[:,1,1]>=32.)
    with np.load(path) as a:
        np.testing.assert_array_equal(q.center,a['ids'])
        np.testing.assert_array_equal(n,a['n'])
        np.testing.assert_array_equal(high,a['high'])
        np.testing.assert_array_equal(valid,a['selected'])
        gap = v.near(levels,a['weights'])
    diff = sum(abs(a[0,0]-a[1,0])>=.01 for a in levels[valid])
    count = int(valid.sum())
    passed = count>0 and diff>=count/100.
    if phase=='held':
        passed = passed and count>=len(dense)*.8
    split = {}
    for value,group in enumerate(('ordinary','high')):
        subset = q[valid&(high==value)]
        distinct = len(set(subset.pair))
        plates = len(set(zip(subset.experiment,subset.plate)))
        amount = len(set(subset.line))
        split[group] = dict(dense=int((high[dense]==value).sum()),wells=len(subset),pairs=distinct,
                            lines=amount,plates=plates)
        passed = passed and (min(distinct/20.,amount/5.,plates/5.)>=1 if phase=='development' else bool(len(subset)))
    return {'pass':bool(passed),'wells':len(q),'dense':len(dense),'supported':count,
            'different':int(diff),'strata':split},gap


def sources():
    v.checked(prev.OUT/'SHA256SUMS','577424c408cad5dbce233cf617f4c23685f91064a779610ab34dbe74b64a77d7')
    check = json.loads(v.checked(prev.OUT/'verification.json',
            'b98dc2c98de3d9f3ccde0368f5f37820f05551dc90ddd76206b652c5289641f7').read_text())
    assert check['issued']==ISSUED
    v.checked(Path(prev.__file__),check['reviewer'])
    pin = ISSUED
    packets = []
    for base in [prev.OUT,prev.pre.OUT,prev.pre.pre.OUT,prev.pre.pre.pre.OUT,
                 prev.pre.pre.pre.pre.OUT,parent.OUT,earlier.OUT/'linked',earlier.OUT,earlier.audit.OUT]:
        directory = base/'issued'
        info = json.loads(v.checked(directory/'issued.json',pin).read_text())
        packets.append({k:v.checked(directory/k,h) for k,h in info['files'].items()})
        pin = info['parent']
    assert pin==earlier.audit.PARENT
    older = earlier.audit.chain(pin)
    rows,votes,n,singles,y = prev.pre.pre.records(packets[3],older)
    split = earlier.linked_folds(rows)
    estimates = [votes]
    counts = {}
    for label,idx in [('linked',6),('original',7)]:
        held = np.zeros(len(rows),int)
        counts[label] = []
        with np.load(packets[idx]['training.npz']) as fit:
            np.testing.assert_array_equal(rows.center,fit['ids'])
            for k in range(4):
                a,b = (np.flatnonzero(split!=k),np.flatnonzero(split==k)) if idx==6 else earlier.indices(rows,k)
                np.testing.assert_array_equal(a,fit['train'+str(k)])
                np.testing.assert_array_equal(b,fit['validation'+str(k)])
                train,test = rows.iloc[a],rows.iloc[b]
                assert set(train.pair).isdisjoint(test.pair)
                assert set(zip(train.site,train.experiment,train.plate)).isdisjoint(
                                zip(test.site,test.experiment,test.plate))
                held[b] += 1
                counts[label].append([len(a),len(b)])
            np.testing.assert_array_equal(held,1)
            estimates.append(np.vstack([fit['pred'][:len(y)],fit['receiving'].mean(axis=0)]))
    p = np.column_stack(estimates)
    with np.load(packets[2]['training.npz']) as z:
        np.testing.assert_array_equal(z['ids'],rows.center)
        v.near(p,z['p'])
    return rows,p,n,singles,y,counts


def check(pin):
    folder = OUT/'eligibility'
    saved = json.loads(v.checked(folder/'eligibility.json',pin).read_text())
    assert saved['study']==1008 and saved['parent']==ISSUED
    v.checked(Path('docs/systems_growth_absence_plan.md'),saved['plan'])
    v.checked(Path('scripts/systems_growth_absence_support.py'),saved['code'])
    rows,p,donors,singles,y,counts = sources()
    assert len(y)==len(rows)==46870 and len(p)==len(donors)==len(singles)==62017
    reviewed = dict(study=1008,eligibility=pin,prior=ISSUED,folds=counts,panels={},errors={},
                    reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    start = 0
    for phase in ('development','held'):
        for site in ('FF','FG'):
            panel = site+'_'+phase
            name = panel+'.npz'
            path = v.checked(folder/name,saved['files'][name])
            entry,gap = validate(site,phase,path)
            assert entry==saved['panels'][panel]
            with np.load(path) as z:
                stop = start+len(z['ids'])
                np.testing.assert_array_equal(z['n'],donors[start:stop])
                np.testing.assert_array_equal(z['high'],singles[start:stop,1]>110.)
                start = stop
            reviewed['panels'][panel] = entry
            reviewed['errors'][panel] = gap
            print(panel,gap,flush=True)
    reviewed['eligible'] = all(r['pass'] for r in reviewed['panels'].values())
    assert reviewed['eligible']==saved['eligible'] and start==len(p)
    path = OUT/'support_review.json'
    with path.open('x') as out:
        json.dump(reviewed,out,indent=2,allow_nan=False)
        out.write('\n')
    print(hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)


if __name__=='__main__':
    check(sys.argv[1])
