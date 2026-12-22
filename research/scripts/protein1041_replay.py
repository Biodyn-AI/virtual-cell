"""Independent double-precision replay of 1041 fitted networks and calibrations."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from scripts import protein1041_issue as issue
from scripts.five_expected_rank_run import checked,read,write

LOCK = 'df4ec3c68b7d6a23c7b69a4e91da44e396807b6cab0dd12a29eb0d289c90e1ed'


def conditional(design,precision,residual,shared):
    """Assemble all coefficients in one matrix, without the model's elimination."""
    people,n,markers,width = design.shape
    d = width-shared
    size = shared+d*people
    matrix = np.eye(size)
    rhs = np.zeros(size)
    indices = []
    for i in range(people):
        ids = np.r_[0:shared,shared+d*i:shared+d*(i+1)]
        x = design[i]
        weighted = (precision[i]@x).reshape(n*markers,width)
        matrix[np.ix_(ids,ids)] += weighted.T@x.reshape(n*markers,width)
        rhs[ids] += weighted.T@residual[i].reshape(-1)
        indices.append(ids)
    return np.linalg.solve(matrix,rhs)[indices]


def replay(model,z,y,lengths):
    w = {k:v.detach().numpy().astype(float) for k,v in model.state_dict().items()}

    def layer(x,key,nonlinear=False):
        a = x@w[key+'.weight'].T+w[key+'.bias']
        return a*expit(a) if nonlinear else a

    n = y.shape[1]
    h = layer(layer(z,'encode.0',True),'encode.2',True)
    summary = np.c_[h[:,:n].mean(1),np.log1p(y).mean(1)/3,(y>0).mean(1)]
    c = layer(summary,'context.0',True)
    h = layer(np.concatenate([h,np.repeat(c[:,None,:],z.shape[1],1)],axis=2),'combine.0',True)
    initial = layer(h,'initial')
    basis = np.tanh(layer(h,'basis').reshape(*z.shape[:2],6,54))
    basis -= basis[:,:n].mean(1,keepdims=True)
    noise = layer(h[:,:n],'noise')
    precision = (.15+1.7*expit(noise[:,:,:6,None]))*np.eye(6)
    if model.mode=='joint':
        factors = np.tanh(noise[:,:,6:]).reshape(len(z),n,6,2)
        precision += np.einsum('bnij,bnkj->bnik',factors,factors)*.5
    elif model.mode=='separate':
        basis *= (np.arange(54)%6==np.arange(6)[:,None])
    else:
        assert model.mode=='unit'
        precision = np.broadcast_to(np.eye(6),precision.shape)
    basis *= .12 if model.mode=='separate' else .05
    target = (rankdata(y,axis=1)-.5)/n

    def forecast(start,end,rotate=False):
        if start==end:
            raw = initial[:,n:]
        else:
            e = (np.roll(target,1,1) if rotate else target)-initial[:,:n]
            e -= e.mean(1,keepdims=True)
            cols = basis[:,:,:,start:end]
            coeff = conditional(cols[:,:n],precision,e,36-start)
            raw = initial[:,n:]+np.einsum('bnkd,bd->bnk',cols[:,n:],coeff)
        return np.vstack([issue.net.twin.project(r[:m]) for r,m in zip(raw,lengths,strict=True)])
    full = forecast(0,54)
    if model.mode!='joint':
        return [full]
    return full,forecast(0,0),forecast(0,54,True),forecast(0,36),forecast(36,54)


def recover(models,z,y,ends):
    length = np.diff(np.r_[0,ends])
    direct,prior,displaced,pooled,personal = replay(models['joint'],z.astype(float),y.astype(float),length)
    others = [replay(models[k],z.astype(float),y.astype(float),length)[0] for k in ('separate','unit')]
    return np.stack([direct,*others,prior,displaced,pooled,personal])


def coordinates(a,b,p):
    x = p-np.stack([a,b])
    return x-x.mean(axis=1,keepdims=True)


def refit(records):
    # Reconstruct each three-column system per marker, then share only the
    # two common coefficients across markers by explicit index accumulation.
    matrix = np.broadcast_to(.002*np.eye(14),(7,14,14)).copy()
    rhs = np.zeros((7,14))
    for group in records:
        scale = np.mean([np.mean(e**2) for *_,e in group])
        for a,b,direct,error in group:
            scale_i = 1/(scale*len(group)*4*error.size)
            for i,p in enumerate(direct):
                changes = coordinates(a,b,p)
                for k in range(6):
                    ids = [0,1,2+2*k,3+2*k]
                    x = np.tile(changes[:,:,k],(2,1))
                    matrix[i][np.ix_(ids,ids)] += scale_i*x@x.T
                    rhs[i,ids] -= scale_i*x@error[:,k]
    return np.stack([np.linalg.lstsq(x,y,rcond=None)[0] for x,y in zip(matrix,rhs,strict=True)])


def correction(a,b,direct,weights):
    result = []
    for p,w in zip(direct,weights,strict=True):
        slopes = w[:2]+w[2:].reshape(6,2)
        result.append(a+np.einsum('knm,mk->nm',coordinates(a,b,p),slopes))
    return np.stack(result)


def verify(root,pin):
    if not __debug__:
        raise RuntimeError('Assertions required')
    issue.frozen(root,LOCK)
    receipt = read(checked(root/'issued.json',pin))
    assert receipt['plan']==issue.net.PLAN and receipt['lock']==LOCK and receipt['names']==issue.NAMES
    profiles = read(checked(root/'profiles/issued.json',receipt['profiles']))
    nets = issue.networks(root,profiles['fits'])
    sites = issue.bank.source.site_map()
    reports = {}
    for site,people in sites.items():
        name = site+'.npz'
        ids,z,y,ends = issue.net.twin.example(people)
        estimates = np.mean([recover(group,z.numpy(),y.numpy(),ends) for group in nets],0)
        with np.load(checked(root/'profiles'/name,profiles['files'][name])) as f:
            np.testing.assert_array_equal(f['ids'],ids)
            np.testing.assert_array_equal(f['ends'],ends)
            gap = float(np.max(np.abs(estimates-f['pred'])))
            assert gap<2.e-6,gap
        reports[site] = dict(cells=len(ids),people=len(people),direct_gap=gap)
        print('Network',site,gap,flush=True)
    reader = issue.bank.base.reader()
    for i,pair_pin in enumerate(receipt['pairs']):
        path = root/str(i)
        proof = read(checked(path/'issued.json',pair_pin))
        pair,allowed,expected,rows = issue.rows(root,profiles,i)
        assert proof['pair']==pair and proof['allowed']==allowed
        records = []
        for j,site in enumerate(allowed):
            group = []
            for key,_,a,b,p in rows(site):
                target = issue.bank.base.targets(reader,allowed,site,key)
                group.append((a,b,p,a-target))
            np.testing.assert_allclose(np.mean([np.mean(e**2) for *_,e in group]),expected[j],atol=2.e-13,rtol=0.)
            records.append(group)
        w = refit(records)
        del records,group
        with np.load(checked(path/'fit.npz',proof['files']['fit.npz'])) as f:
            fit_gap = float(abs(w-f['weights']).max())
            assert fit_gap<2.e-10
        for site in pair:
            ids,blocks = [],[]
            for _,keys,a,b,p in rows(site):
                calibrated = [issue.net.twin.project(arr) for arr in correction(a,b,p,w)]
                ids.append(keys)
                blocks.append(np.concatenate([np.stack(calibrated),p[:3]]))
            name = site+'.npz'
            with np.load(checked(path/name,proof['files'][name])) as f:
                np.testing.assert_array_equal(f['ids'],np.concatenate(ids))
                gap = float(np.max(abs(np.concatenate(blocks,1)-f['pred'])))
                assert gap<2.e-11
            reports[site].update(fit_gap=fit_gap,forecast_gap=gap)
            print('Calibration',site,gap,flush=True)
    assert all('forecast_gap' in r for r in reports.values())
    print(write(root/'replay.json',dict(study=1041,issue=pin,sites=reports)),flush=True)


if __name__=='__main__':
    verify(Path(sys.argv[1]),sys.argv[2])
