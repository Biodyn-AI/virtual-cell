"""984. Predict an absent line using other historical pairs with similar profiles."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from scripts import systems_growth_coverage_score as prior
from scripts import systems_growth_geometry as grid
from scripts.systems_growth_heterogeneity import assignment

base = prior.base
OUT = base.ROOT/'analyses/2026-12-19-systems-growth-neighbors'
PLAN = '73653032b53998c7b77a8f1096a698d9b9b6b824a0701811e5dc521cdcd8f56d'
PARENT = '2e04dac8a1be559a7500abb1e0a5262646fed9fe90811fb7484a8964e99da471'
NAMES = ['visible984','hidden984','center984','singles984','distant984','shifted984',
         'tree984','tree_center984','switch984','neighbors984']


def panel(raw,growth,group,line):
    """Collapse repeat measurements within each canonical pair, dose and line."""
    n = len(growth)
    mono = raw[:n,:,:3]
    baseline = grid.independent(mono)
    diff = growth-baseline
    symmetric = .5*(diff+diff.transpose(0,2,1))
    records = np.column_stack([np.sort(mono,axis=1).reshape(n,6),symmetric.reshape(n,9),baseline[:,1,1]])
    unique = pd.DataFrame(records).groupby([group[:n],line[:n]]).median()
    matrix = np.full((group.max()+1,line.max()+1,16),np.nan)
    matrix[tuple(unique.index.get_level_values(k) for k in (0,1))] = unique.to_numpy()
    return matrix


def distances(matrix,focus):
    # For each pair combination sum squared differences only on the intersection.
    # The norm of one pair is multiplied by the other pair's observed-line mask.
    observed = np.isfinite(matrix[:,:,0]).astype(float)
    overlap = observed[focus]@observed.T
    penalty = np.where(overlap>=3,1./np.maximum(1.,overlap),np.inf)
    def mean_square(block):
        x = np.nan_to_num(block).reshape(len(matrix),-1)
        norm = (x*x).reshape(*observed.shape,-1).sum(2)
        square = norm[focus]@observed.T+observed[focus]@norm.T-2*(x[focus]@x.T)
        return square.clip(min=0.)/(block.shape[2]*np.maximum(1.,overlap))
    singles = np.arcsinh((100.-matrix[:,:,:6])/25.)
    residual = np.arcsinh(matrix[:,:,6:15]/15.)
    center = mean_square(singles[:,:,[1,4]])+mean_square(residual[:,:,[4]])+penalty
    simple = mean_square(singles)+penalty
    return center,simple,simple+mean_square(residual)


def select(d,focus,fold,k=32,distant=False):
    eligible = (fold[focus,None]!=fold[None,:])&np.isfinite(d)
    value = np.where(eligible,np.round(-d if distant else d,9),np.inf)
    order = np.argsort(value,axis=1,kind='stable')[:,:k]
    return np.where(np.take_along_axis(eligible,order,axis=1),order,-1)


def transfer(matrix,group,line,neighbors,dist,expected,start):
    """One feature row per query. Absent line evidence is represented by zeros."""
    present = np.isfinite(matrix[:,:,0])
    count = present.sum(1)
    center = np.zeros((len(matrix),9))
    center[count>0] = np.nanmedian(matrix[count>0,:,6:15],axis=1)
    focus,lookup = np.unique(group,return_inverse=True)
    assert len(neighbors)==len(focus)==len(dist)
    available = neighbors>=0
    size = available.sum(1)
    average = np.where(available,np.take_along_axis(dist,neighbors,axis=1),0.).sum(1)/size.clip(min=1)
    other = neighbors[lookup]
    observed = (other>=0)&present[other,line[:,None]]
    k = observed.sum(1)
    profile = matrix[other,line[:,None]]
    delta = (profile[:,:,6:15]-center[other]).clip(-60.,60.)
    delta = np.where(observed[:,:,None],delta,0.)
    mean = delta.sum(1)/k.clip(min=1)[:,None]
    spread = np.where(observed,(delta[:,:,4]-mean[:,[4]])**2,0.).sum(1)/k.clip(min=1)
    offset = np.where(observed,profile[:,:,-1]-expected[:,None],0.).sum(1)/k.clip(min=1)
    block = np.column_stack([mean,np.sqrt(spread),offset,k,size[lookup],average[lookup],
                             expected+center[group,4]-start,np.log1p(count[group])])
    block[size[lookup]==0] = 0.
    return block


def high(n,total,k,size):
    return (size>0)&(9*(total*size-n*k)<=(total-1)*size)


def features(rows,raw,growth,start):
    n = len(growth)
    group,line = grid.codes(rows)
    assert set(line[:n])==set(line)
    fold = assignment(rows,n)
    matrix = panel(raw,growth,group,line)
    source_fold = np.full(len(matrix),-1)
    source_fold[group] = fold
    np.testing.assert_array_equal(source_fold[group],fold)
    focus = np.unique(group[n:])
    center,single,full = distances(matrix,focus)
    expected = grid.independent(raw[n:,:,:3])[:,1,1]
    bank,roster = [],[]
    for name,d in zip(('center','single','distant','shifted','full'),(center,single,full,full,full),strict=True):
        nearest = select(d,focus,source_fold,distant=name=='distant')
        query = (line[n:]+int(name=='shifted'))%matrix.shape[1]
        z = transfer(matrix,group[n:],query,nearest,d,expected,start)
        if name=='center':
            z[:,[0,1,2,3,5,6,7,8]] = 0.
        assert np.isfinite(z).all()
        bank.append(z)
        roster.append(nearest)
    count = np.isfinite(matrix[:,:,0]).sum(1)[group[n:]]
    active = high(count,matrix.shape[1],bank[-1][:,11],bank[-1][:,12])
    return dict(features=np.stack(bank),neighbors=np.stack(roster),focus=focus,fold=fold,
                donors=count,active=active)


def issue():
    torch.set_num_threads(1)
    assert __debug__ and base.digest(Path('docs/systems_growth_neighbors_plan.md'))==PLAN
    banks = prior.load(PARENT)
    target = OUT/'issued'
    target.mkdir()
    files,blocks,anchors,counts = {},[],[],[]
    for phase in ('development','held'):
        for site,(frame,labels,values) in banks.items():
            rows,raw,y,x,residual,w = grid.source.data(site,phase)
            with np.load(grid.archived(site,'history')) as f:
                growth = grid.select(rows.iloc[:len(y)],f,y)
            block = features(rows,raw,growth,x[:,84])
            if phase=='held':
                np.testing.assert_array_equal(rows.center.to_numpy()[len(y):],frame.center)
                upper = .5*(values[:,labels.index('linear979')]+values[:,labels.index('uncorrected979')])
                anchors.append(np.where(block['active'],upper,values[:,labels.index('low979')]))
                counts.append(block['donors'])
            key = site+'_'+phase+'.npz'
            np.savez(target/key,ids=rows.center.to_numpy()[len(y):],support=rows.center.to_numpy()[:len(y)],
                     start=x[:,84],**block)
            files[key] = base.digest(target/key)
            blocks.append((x,residual,w,block['features']))
            print(key,len(x),int(block['active'].sum()),flush=True)
    x,y,w,z = zip(*blocks)
    chosen = np.concatenate(anchors)
    outputs,act = grid.calibrate(np.vstack(x),np.concatenate(y[:2]),np.concatenate(w[:2]),
                               np.concatenate(y[2:]),chosen,np.concatenate(z,axis=1))
    pred = np.column_stack([outputs[:,:-1],chosen,outputs[:,-1]])
    assert np.isfinite(pred).all() and pred.shape==(15147,len(NAMES))
    for (site,(r,labels,old)),new,exposed,count in zip(banks.items(),np.split(pred,[11187]),
                                            np.split(act,[11187],axis=2),counts,strict=True):
        prior.unique(np.column_stack([old,new]))
        name = site+'.npz'
        np.savez(target/name,ids=r.center.to_numpy(),names=NAMES,values=new,activation=exposed,donors=count)
        files[name] = base.digest(target/name)
    receipt = dict(study=984,plan=PLAN,code=base.digest(Path(__file__)),files=files,parent=PARENT,
                   history=grid.HISTORY,numpy=np.__version__,torch=torch.__version__)
    dest = target/'issued.json'
    dest.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(base.digest(dest),flush=True)


if __name__=='__main__':
    issue()
