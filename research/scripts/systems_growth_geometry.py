"""951. Link within-grid and across-line growth slopes using historical wells only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

from scripts import systems_growth_interactions_score as prior
from scripts.systems_growth_factors import codes
from scripts.systems_growth_transfer import calibrate
from scripts.systems_growth_transport import unique

base = prior.base
source = prior.src.source
OUT = base.ROOT/'analyses/2026-12-19-systems-growth-geometry'
PLAN = 'cd65fcd248b385bf4dc46737b1d43d1d014a46a93073f67681e4e460abbda67e'
PARENT = '1b420ffb676477912f9a95e9929453490e2c8240c4a764f61c1d01d146ac2051'
HISTORY = '05fbe2405d108e416efc0055214dbcce03d15b43565856e78250163e6ced275a'
NAMES = ['visible951','hidden951','center951','summary951','uncoupled951',
         'reversed951','tree951','tree_center951','geometry951']
MODES = ['center','summary','uncoupled','reversed','full']
GRID = ['dose_half','dose_ordered','dose_equal','forest_grid']
WELLS = ['r0','r1','r2','r3','center','r4','r5','r6','r7']


def archived(site,suffix):
    return base.release('nci_dose_history_historical',HISTORY)(site+'_'+suffix+'.npz')


def legacy(site,ids,labels,p):
    with np.load(archived(site,'bank')) as f:
        np.testing.assert_array_equal(f['ids'],ids)
        names,values = f['names'].tolist(),f['values']
    assert len(names)==497 and names[:169]==labels[:169]
    np.testing.assert_array_equal(values[:,:169],p[:,:169])
    return ['old231.'+k for k in names[169:]],values[:,169:]


def select(rows,packet,y):
    # Authenticate the nine physical IDs in order before selecting historical growth.
    ids = packet['ids']
    index = pd.Index(ids[:,1,1]).get_indexer(rows.center)
    assert (index>=0).all() and len(set(index))==len(y)
    np.testing.assert_array_equal(ids[index].reshape(-1,9),rows[WELLS])
    growth = packet['growth'][index]
    assert np.isfinite(growth).all()
    np.testing.assert_array_equal(growth[:,1,1],y)
    return growth


def independent(x):
    a,b = x[:,0,:,None],x[:,1,None,:]
    low = np.minimum(a,b)
    return np.where(low<0,low,a.clip(max=100)*b.clip(max=100)/100.)


def positions(x):
    s = np.arcsinh((100.-x)/25.)
    a,b = np.broadcast_arrays(s[:,0,:,None],s[:,1,None,:])
    grid = np.stack([a,b,a*b],axis=-1).reshape(len(x),9,3)
    return grid,np.column_stack([grid[:,4],s[:,:,::2].reshape(-1,4)])


def local(x,y,q,start):
    """Fit common coefficients on all donor lines of an exact pair and dose."""
    z,raw = positions(x)
    mean = raw.mean(0)
    design,test = raw-mean,positions(q)[1]-mean
    residual = (y-independent(x)).reshape(-1,9)
    middle = residual[:,4]
    target = middle-middle.mean()
    neighbors = [0,1,2,3,5,6,7,8]
    change = z[:,neighbors]-z[:,[4]]
    diff = residual[:,neighbors]-middle[:,None]
    # The eight intercepts encode systematic differences from the central position.
    dummy = np.tile(np.eye(8),(len(x),1))
    all_terms = np.column_stack([change.reshape(-1,3),dummy])
    offset = independent(q)[:,1,1]+middle.mean()-start
    # Match the first three of seven across-line slopes to the within-line slopes.
    link = np.zeros((3,18))
    link[:,:3],link[:,7:10] = np.eye(3),-np.eye(3)
    base_gram = np.diag([6.]*7+[2.]*11)
    base_gram[:7,:7] += design.T@design
    bank = []
    for mode in MODES:
        gram = base_gram.copy()
        inputs = all_terms.copy()
        if mode=='center':
            inputs[:] = 0.
        if mode=='summary':
            inputs[:,:3] = 0.
        gram[7:,7:] += inputs.T@inputs/8.
        if mode in ('full','reversed'):
            gram += 6.*(link.T@link)
        delta = diff[:,::-1] if mode=='reversed' else diff
        rhs = np.r_[design.T@target,inputs.T@delta.ravel()/8.]
        beta = np.linalg.solve(gram,rhs)
        shift = test@beta[:7]
        rms = np.sqrt(np.mean((target-design@beta[:7])**2))
        constant = np.r_[rms,np.log1p(len(x)),beta[:3],beta[7:]]
        bank.append(np.column_stack([offset,shift,offset+shift,np.tile(constant,(len(q),1))]))
    return np.stack(bank)


def transfer(rows,raw,growth,start):
    n = len(growth)
    group,line = codes(rows)
    reverse = rows['first'].astype(str).to_numpy()>rows.second.astype(str).to_numpy()
    singles = np.where(reverse[:,None,None],raw[:,::-1,:3],raw[:,:,:3])
    grid = np.where(reverse[:n,None,None],growth.transpose(0,2,1),growth)
    profiles = pd.DataFrame(np.column_stack([singles[:n].reshape(-1,6),grid.reshape(-1,9)]))
    collapsed = profiles.groupby([group[:n],line[:n]]).median()
    donors = collapsed.groupby(level=0).indices
    values = collapsed.to_numpy()
    features = np.zeros((5,len(start),19))
    count = np.zeros(len(start),int)
    for key,j in pd.Series(group[n:]).groupby(group[n:]).indices.items():
        i = donors.get(key,[])
        count[j] = len(i)
        if len(i)>=3:
            features[:,j] = local(values[i,:6].reshape(-1,2,3),values[i,6:].reshape(-1,3,3),
                                  singles[n+j],start[j])
    assert np.isfinite(features).all()
    return features,count


def issue():
    torch.set_num_threads(1)
    assert __debug__ and base.digest(Path('docs/systems_growth_geometry_plan.md'))==PLAN
    banks = prior.load(PARENT)
    target = OUT/'issued'
    target.mkdir()
    files,blocks,anchors = {},[],[]
    for phase in ('development','held'):
        for site,(frame,labels,values) in banks.items():
            rows,raw,y,x,residual,w = source.data(site,phase)
            if phase=='held':
                np.testing.assert_array_equal(rows.center.to_numpy()[len(y):],frame.center)
                anchors.append(.5*(values[:,labels.index('no_noise897')]+values[:,labels.index('raw906')]))
            key = site+'_'+phase+'.npz'
            with np.load(archived(site,'history')) as f:
                growth = select(rows.iloc[:len(y)],f,y)
            bank,count = transfer(rows,raw,growth,x[:,84])
            np.savez(target/key,ids=rows.center.to_numpy()[len(y):],support=rows.center.to_numpy()[:len(y)],
                     start=x[:,84],features=bank,donors=count)
            files[key] = base.digest(target/key)
            blocks.append((x,residual,w,bank))
            print(key,len(x),int((count<3).sum()),flush=True)
    x,y,w,features = zip(*blocks)
    pred,activation = calibrate(np.vstack(x),np.concatenate(y[:2]),np.concatenate(w[:2]),
                               np.concatenate(y[2:]),np.concatenate(anchors),np.concatenate(features,axis=1))
    assert np.isfinite(pred).all() and pred.shape==(15147,len(NAMES))
    for (site,(r,labels,old)),new,exposed in zip(banks.items(),np.split(pred,[11187]),
                                            np.split(activation,[11187],axis=2),strict=True):
        extra,previous = legacy(site,r.center,labels,old)
        assert len(extra)==328 and np.isfinite(previous).all()
        unique(np.column_stack([old,previous,new]))
        name = site+'.npz'
        np.savez(target/name,ids=r.center.to_numpy(),names=NAMES,values=new,activation=exposed)
        files[name] = base.digest(target/name)
    receipt = dict(study=951,plan=PLAN,code=base.digest(Path(__file__)),files=files,parent=PARENT,
                   history=HISTORY,numpy=np.__version__,torch=torch.__version__)
    dest = target/'issued.json'
    dest.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(base.digest(dest),flush=True)


if __name__=='__main__':
    issue()
