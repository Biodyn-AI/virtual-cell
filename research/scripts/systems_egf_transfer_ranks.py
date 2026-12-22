"""Cross-fit conditional rank responses using predicted, never measured, auxiliary assays."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
import torch
from torch import nn
from xgboost import XGBRegressor

from scripts import systems_egf_rank as prior
from scripts.systems_promoters_issue import digest, guard, inventory, REPO, resources
from scripts.systems_cis_dynamics_test import csv_table
from vhcell.systems_field import build_field
from vhcell.systems_source_field import compare, contenders

PLAN = 'aea4c4bca2378d2e5346a2a829ec5dab4f9eff17aac0ad088739db53b1462672'
FILES = ('docs/repeat_systems_egf_transfer_ranks_plan.md','scripts/systems_egf_transfer_ranks.py',
         'tests/test_systems_egf_transfer_ranks.py')
MODES = ('transfer','own','no_bio','linear')
NEW = ['862.'+k for k in (*MODES,'tree','neural')]
EARLIER = ['860.'+k for k in prior.model.NAMES]
NAMES = EARLIER+NEW
CONTROLS = ['860.'+k for k in ('statistical','conventional',*prior.model.CONTROLS)]+NEW[-2:]


def field():
    labels,spec = build_field(NAMES)
    g = contenders(NAMES,spec,len(EARLIER),CONTROLS,[NEW[0]])[NEW[0]]
    g['unrestricted'] = np.flatnonzero(np.arange(len(labels))!=len(EARLIER))
    return labels,spec,g


def align(folds,outer,parts,labels):
    rows,values,truth = [],[],[]
    if set(labels)!=set(range(4))-{outer}:
        raise ValueError('Missing inner fit')
    for k,item in labels.items():
        key = ''.join(sorted(str(outer)+str(k)))
        part = parts[key]
        ids = item['test']
        if (not np.array_equal(part['ids'],np.flatnonzero(np.isin(folds,[outer,k])))
                or (np.diff(ids)<=0).any() or np.any(folds[ids]!=k)
                or item['y'].shape!=ids.shape or not len(ids)):
            raise ValueError('Exposure across folds')
        rows.append(ids)
        values.append(part['pred'][:9,np.searchsorted(part['ids'],ids)].transpose(1,0,2))
        truth.append(item['y'])
    return np.concatenate(rows),np.concatenate(values),np.concatenate(truth)


def features(p,bio,held,j,mode):
    # The first nine forecasts are nonconstant. Exclude the summary controls.
    scale = np.maximum(1.e-6,np.median(abs(p[~held]),axis=(0,1)))
    cols = [j]+([] if mode=='own' else [k for k in range(p.shape[2]) if k!=j])
    z = (p[:,:,cols]/scale[cols]).transpose(0,2,1).clip(-20.,20.)
    consensus = z.mean(2)
    x = z.reshape(len(p),-1)
    penalties = np.full(x.shape[1],.012)
    penalties[:9] = .002
    if mode!='linear':
        # Amplitude, inter-method disagreement and cross-panel consistency.
        tensors = [consensus*np.tanh(abs(consensus)),z.std(2),consensus*np.tanh(consensus),
                   np.tanh(consensus)*np.tanh(abs(consensus[:,:1]))]
        if mode!='no_bio':
            context = prior.model.cis.standard(bio,~held).clip(-3.,3.)
            tensors.extend((context,(context[:,:,None]*consensus[:,None,:]).reshape(len(p),-1)))
        extras = np.column_stack(tensors)
        x = np.column_stack((x,extras))
        penalties = np.r_[penalties,np.full(extras.shape[1],.025)]
    return np.column_stack((x,np.ones(len(p)))),np.r_[penalties,.05],scale[j]


def network(x,held,y):
    # Same input data as the proposed regression. Two shallow hidden layers.
    z = torch.tensor(x,dtype=torch.float32)
    train = z[~held]
    truth = torch.tensor(y,dtype=torch.float32)
    estimates = []
    for seed in (862,1862,2862):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(z.shape[1],48),nn.SiLU(),nn.Dropout(.12),
                            nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
        opt = torch.optim.AdamW(net.parameters(),lr=.004)
        for _ in range(12):
            for batch in torch.randperm(len(train)).split(384):
                error = net(train[batch]).ravel()-truth[batch]
                loss = torch.sqrt(error.square()+.06**2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            estimates.append(net(z[held]).ravel().numpy())
    return np.mean(estimates,0)


def fit(p,bio,held,y,j):
    if (p.ndim!=3 or p.shape[1]!=9 or bio.shape[0]!=len(p) or held.dtype!=bool
            or held.shape!=(len(p),) or y.shape!=((~held).sum(),) or not np.isfinite(y).all()
            or not np.isfinite(p).all() or (abs(y)>1).any()):
        raise ValueError('Invalid calibration')
    predictions = []
    for mode in MODES:
        x,penalty,scale = features(p,bio,held,j,mode)
        train = x[~held]
        prior_weights = np.zeros(x.shape[1])
        prior_weights[:9] = 1./9
        def objective(w):
            residual = train@w-y/scale
            rho = np.sqrt(residual**2+.05**2)
            delta = w-prior_weights
            loss = rho.mean()+np.sum(penalty*delta**2)
            grad = train.T@(residual/rho)/len(train)+2*penalty*delta
            return loss,grad
        sol = minimize(objective,prior_weights,method='L-BFGS-B',jac=True,
                       options={'maxiter':600,'ftol':1.e-11})
        if not sol.success:
            raise ArithmeticError(sol.message)
        predictions.append(scale*(x[held]@sol.x))
    x,_,scale = features(p,bio,held,j,'transfer')
    tree = XGBRegressor(objective='reg:absoluteerror',n_estimators=140,max_depth=4,
                        learning_rate=.055,subsample=.85,colsample_bytree=.7,min_child_weight=40,
                        tree_method='hist',max_bin=64,n_jobs=1,random_state=862)
    predictions.append(scale*tree.fit(x[~held],y/scale).predict(x[held]))
    predictions.append(scale*network(x,held,y/scale))
    return np.stack(predictions).clip(-1.,1.)

def stamp():
    return {f:digest(REPO/f) for f in FILES}


def train(dest,pin,k):
    folder = dest.parent/'2026-12-19-systems-egf-rank'
    context = dest.parent/'2026-12-19-systems-egf-context/issued'
    rank = dest.parent/'2026-12-19-systems-egf-rank-folds/issued'
    keys = prior.parents(k)
    output = dest/f'transfer{k}.npz'
    receipt = dest/f'fold{k}.json'
    allowed = [folder/'issued/issued.json',rank/'issued.json',context/'issued.json',
               context/'profiles.npz',output,receipt,dest/'program.sha256']
    for key in [str(k),*keys]:
        allowed.extend(folder/('fold'+key)/name for name in ('predictions.npz','issued.json'))
    inner = [int(key.replace(str(k),'')) for key in keys]
    paths = {i:prior.layout(rank/'calibration',f'{k}_{i}') for i in inner}
    for items in paths.values():
        allowed.extend(items)
    sys.addaudithook(guard(allowed))
    resources()
    frozen = stamp()
    if (frozen[FILES[0]]!=PLAN or {s[66:]:s[:64] for s in (dest/'program.sha256').read_text().splitlines()}!=frozen
            or digest(folder/'issued/issued.json')!=pin or digest(rank/'issued.json')!=prior.RANK):
        raise ValueError('Unregistered source or protocol')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lineage = json.loads((folder/'issued/issued.json').read_bytes())['inputs']
    outer = prior.restore(folder,str(k),lineage[str(k)],prior.stamp())
    note = json.loads((folder/f'fold{k}/issued.json').read_bytes())
    parts = {key:prior.restore(folder,key,note['inputs'][key],prior.stamp()) for key in keys}
    calibration = json.loads((rank/'issued.json').read_bytes())['calibration']
    source = inventory(context,prior.CONTEXT,['profiles.npz'])['profiles.npz']
    with np.load(source) as f:
        np.testing.assert_equal(f['genes'],outer['genes'])
        line = f['line']
        column, = np.flatnonzero(f['line_names']=='MCF-10A')
    stats,relative = prior.model.basis.profile(line)
    bio = np.column_stack((stats,relative[:,column]))
    held = outer['ids']
    predictions = []
    for j in range(len(prior.SERIES)):
        labels = {}
        for i in inner:
            path = paths[i][j]
            if digest(path)!=calibration['/'.join(path.parts[-2:])]:
                raise ValueError('Unregistered calibration label')
            with np.load(path) as f:
                labels[i] = dict(f)
        rows,x,y = align(outer['fold'],k,parts,labels)
        z = outer['pred'][-len(prior.model.BASE):][:9].transpose(1,0,2)
        bank = np.concatenate((x,z))
        ids = np.r_[rows,held]
        forecasts = fit(bank,bio[ids],outer['fold'][ids]==k,y,j)
        predictions.append(forecasts)
    pred = np.stack(predictions,2)
    if not np.isfinite(pred).all() or frozen!=stamp():
        raise ValueError('Malformed forecasts or code change')
    with output.open('xb') as f:
        np.savez_compressed(f,ids=held,pred=pred,names=NEW)
    with receipt.open('x') as out:
        print(json.dumps(dict(code=frozen,file=digest(output),prior=pin,k=k),sort_keys=True),file=out)
    print(k,digest(receipt),flush=True)


def scores(dest,pin,receipts):
    from scripts import systems_egf_rank_test as earlier
    code = stamp()
    if code[FILES[0]]!=PLAN or len(receipts)!=4 or earlier.LABELS!=EARLIER:
        raise ValueError('Changed plan or roster')
    reference = dest.parent/'2026-12-19-systems-egf-rank/issued'
    path = inventory(reference,pin,['predictions.npz'])['predictions.npz']
    with np.load(path) as f:
        fold = f['fold']
    p = np.full((len(NEW),len(fold),3),np.nan)
    for k,item in enumerate(receipts):
        path = dest/f'transfer{k}.npz'
        receipt = dest/f'fold{k}.json'
        if digest(receipt)!=item or json.loads(receipt.read_bytes())!=dict(code=code,file=digest(path),prior=pin,k=k):
            raise ValueError('Changed fit')
        with np.load(path) as f:
            np.testing.assert_equal(f['ids'],np.flatnonzero(fold==k))
            np.testing.assert_equal(f['names'],NEW)
            p[:,f['ids']] = f['pred']
    if not np.isfinite(p).all():
        raise ValueError('Missing predictions')
    y,previous,chrom,source = earlier.inputs(dest.parent,pin)
    all_p = np.concatenate((previous,p))
    labels,spec,g = field()
    assert [labels[i] for i in g['historical']]==earlier.field()[0]
    panels,summary = {},[]
    for key,cols in earlier.PANELS.items():
        v,n,roster = earlier.totals(y,all_p,chrom,cols,spec)
        path = dest/(key+'.npz')
        with path.open('xb') as f:
            np.savez_compressed(f,chromosome=roster,counts=n,values=v)
        direct = np.zeros(len(labels))
        for i,(a,b,w) in enumerate(spec):
            direct[i] = np.mean([np.nanmean(abs(y[:,j]-w*all_p[a,:,j]-(1-w)*all_p[b,:,j])) for j in cols])
        np.testing.assert_allclose(direct,earlier.points(v,n),atol=1.e-14,rtol=0.)
        records = panels[key] = dict(runs={},totals=digest(path),genes=n.sum(1).tolist(),
                                    ranking=earlier.ranking(labels,direct,'860.zero'))
        for draws in earlier.DRAWS:
            rows = compare(v,n,labels,len(NAMES),{NEW[0]:g},draws,637)[NEW[0]]
            records['runs'][str(draws)] = rows
            for row in rows:
                line = dict(endpoint=key,**row)
                line['omission_min'] = min(line.pop('omissions'))
                summary.append(line)
                if row['comparison'] in ('field','controls','historical','unrestricted'):
                    print(key,draws,row['comparison'],row['winner'],row['gain_pct'],flush=True)
    conclusions = earlier.decisions(panels)
    for label,outcome in conclusions.items():
        passing = []
        for key,panel in panels.items():
            for rows in panel['runs'].values():
                row, = [v for v in rows if v['model']+'/'+v['comparison']==label]
                if key in ['Weizmann','GSE14987']:
                    passing.append(min(row['gain'],row['lower_97_5'],*row['omissions'])>0)
                else:
                    passing.append(row['upper_97_5']>=0)
        assert outcome==all(passing)
    result = dict(study=862,code=code,prior=pin,receipts=receipts,rank=source,seed=637,
                  scoring=earlier.stamp(),names=NAMES,panels=panels,decisions=conclusions,
                  table=csv_table(dest/'summary.csv',summary))
    final = dest/'comparisons.json.gz'
    with final.open('xb') as f:
        f.write(gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))
    print(digest(final),flush=True)


if __name__=='__main__':
    dest,pin,key = Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3]
    if key=='scores':
        scores(dest,pin,sys.argv[4:])
    elif key in prior.OUTER:
        train(dest,pin,int(key))
    else:
        raise ValueError('Unknown operation')
