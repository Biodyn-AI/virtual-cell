"""1008. Verify eligibility on historical indicators before any model fit."""
from pathlib import Path
import json
import numpy as np
from scripts import systems_growth_signal_score as prior
from scripts.systems_growth_heterogeneity import assignment

base,grid = prior.base,prior.src.grid
OUT = base.ROOT/'analyses/2026-12-19-systems-growth-absence'
PLAN = '0e3cc6a819b82d6424116c79a7368e5a4ed1d892c769372416b43be1fa9b9264'
PARENT = 'd167e633fdaa4429eb768ec002342a6a288f28051e017a8212ecfff01e66d9a4'


def match(membership,fold,group,line):
    assert not membership[group,line].any()
    # With a blank at the queried line, the excluded column contributes
    # zero to intersections. Remove it explicitly from all peer counts.
    table = membership.astype(float)
    sizes = table.sum(1)
    output = np.zeros((len(line),3,4))
    for start in range(0,len(line),128):
        chunk = slice(start,start+128)
        q,l = group[chunk],line[chunk]
        present = table[:,l].T
        other = sizes-present
        held = table[q]
        rest = np.arange(table.shape[1])!=l[:,None]
        rotated = held.copy()
        rotated[rest] = np.roll(held[rest].reshape(len(q),-1),1,axis=1).ravel()
        count = sizes[q,None]
        distances = [abs(count-other),count+other-2.*(held@table.T),
                     count+other-2.*(rotated@table.T)]
        for j,d in enumerate(distances):
            eligible = (d<=12)&(fold[q,None]!=fold)
            w = np.exp(-d/3.)*eligible
            total = w.sum(1)
            rate = (1.+(w*(1.-present)).sum(1))/(2.+total)
            ess = total**2/np.maximum((w*w).sum(1),1.e-30)
            mean = (w*d).sum(1)/np.maximum(total,1.e-30)
            output[chunk,j] = np.column_stack([rate,eligible.sum(1),ess,mean])
    return output


def prepare(rows,length):
    group,line = grid.codes(rows)
    assert rows.line.nunique()==rows.line.iloc[:length].nunique()==60
    split = assignment(rows,length)
    membership = np.zeros((group.max()+1,60),bool)
    membership[group[:length],line[:length]] = True
    block = np.full(len(membership),-1)
    # An unseen dose may belong to a known pair fold. Keep that label,
    # but do not treat an unmeasured dose group as a historical mask.
    block[group] = split
    np.testing.assert_array_equal(block[group],split)
    assert not membership[group[length:],line[length:]].any()
    counts = membership.sum(1)[group[length:]]
    dense = counts>=54
    values = np.zeros((len(dense),3,4))
    # Empty support groups have no historical fold and cannot enter a match.
    keep = membership.any(1)
    assert (block[keep]>=0).all()
    values[dense] = match(membership[keep],block[keep],(np.cumsum(keep)-1)[group[length:][dense]],
                         line[length:][dense])
    return counts,values


def usable(n,weights):
    return (n>=54)&(weights[:,1,1]>=32)&(weights[:,1,2]>=16.)


def review(rows,n,weights,high,phase):
    valid = usable(n,weights)
    dense = n>=54
    different = (abs(weights[:,0,0]-weights[:,1,0])>=.01)&valid
    strata = {}
    ok = 0<valid.sum()<=100*different.sum()
    if phase=='held':
        ok &= 5*valid.sum()>=4*dense.sum()
    for key,mask in [('ordinary',~high),('high',high)]:
        subset = rows[valid&mask]
        plates = len(subset[['experiment','plate']].drop_duplicates())
        strata[key] = dict(dense=int((dense&mask).sum()),wells=len(subset),pairs=subset.pair.nunique(),
                          lines=subset.line.nunique(),plates=plates)
        if phase=='development':
            ok &= subset.pair.nunique()>=20 and subset.line.nunique()>=5 and plates>=5
        else:
            ok &= len(subset)>0
    return {'pass':bool(ok),'wells':len(rows),'dense':int(dense.sum()),'supported':int(valid.sum()),
            'different':int(different.sum()),'strata':strata}


def main():
    assert __debug__ and base.digest(Path('docs/systems_growth_absence_plan.md'))==PLAN
    banks = prior.load(PARENT)
    # This reconstructs the ten votes and checks both 974 exclusion registries.
    _,p,_,_,s,donors = prior.src.training(banks)
    root,pins = prior.src.calibration.original.archives()[891]
    folder = OUT/'eligibility'
    folder.mkdir()
    files,panels = {},{}
    offset = 0
    for phase in ('development','held'):
        for site in ('FF','FG'):
            rows,_,support,_,_,_ = grid.source.data(site,phase)
            r = rows.iloc[len(support):]
            idx = slice(offset,offset+len(r))
            offset += len(r)
            key = site+'_'+phase
            filename = key+'.npz'
            assert base.digest(root/filename)==pins[filename]
            with np.load(root/filename) as z:
                np.testing.assert_array_equal(z['support'],rows.center.iloc[:len(support)])
                np.testing.assert_array_equal(z['ids'],r.center)
                np.testing.assert_array_equal(z['full'][:,0],p[idx,2])
            if phase=='held':
                _,labels,old = banks[site]
                for i,name in [(2,'direct891'),(8,'grid974'),(4,'core974L'),(5,'grid974L'),(6,'boost974L')]:
                    np.testing.assert_array_equal(p[idx,i],old[:,labels.index(name)])
            n,weights = prepare(rows,len(support))
            np.testing.assert_array_equal(n,donors[idx])
            high = s[idx][:,[1,4]].max(1)>110.
            selected = usable(n,weights)
            panels[key] = review(r,n,weights,high,phase)
            np.savez(folder/filename,ids=r.center.to_numpy(),n=n,weights=weights,high=high,selected=selected)
            files[filename] = base.digest(folder/filename)
            print(key,panels[key],flush=True)
    assert offset==len(p)
    record = dict(study=1008,plan=PLAN,parent=PARENT,code=base.digest(Path(__file__)),files=files,
                  panels=panels,eligible=all(q['pass'] for q in panels.values()))
    dest = folder/'eligibility.json'
    dest.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print(base.digest(dest),flush=True)


if __name__=='__main__':
    main()
