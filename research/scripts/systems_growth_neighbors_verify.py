"""984. Independent distance, forecast and score reconstruction."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingRegressor
from scripts import systems_growth_coverage_verify as parent
from scripts.systems_growth_heterogeneity_verify import folds

v,earlier = parent.v,parent.earlier
OUT = parent.OUT.with_name('2026-12-19-systems-growth-neighbors')
ISSUED = '2e04dac8a1be559a7500abb1e0a5262646fed9fe90811fb7484a8964e99da471'
PRIOR = 'd7c2912e7fc37b78803f926cdbeafc25986316e7261f0437d87824aad779f04b'
NAMES = ['visible984','hidden984','center984','singles984','distant984','shifted984',
         'tree984','tree_center984','switch984','neighbors984']
KEYS = ['all','previous']+['979_'+k for k in parent.KEYS]+['singles','controls','matched','new_matched']


def registry(labels):
    base,members,old = parent.registry(labels[:709])
    first = sorted(members[j][0] for j in old[-4])
    members += [(k,) for k in range(709,718)]
    for j in range(708,718):
        members.extend((i,j) for i in first)
        first.append(j)
    members.append((718,))
    names = ['+'.join(labels[i] for i in row) for row in members]
    def include(pool):
        return np.array([j for j,m in enumerate(members) if pool.issuperset(m)])
    seen = set(first)
    singles = np.array([j for j,m in enumerate(members) if len(m)==1 and m[0] in seen])
    matched = {i for j in old[-2] for i in members[j]}|{708}
    recent = {labels.index(k) for k in [*NAMES[2:6],'switch984']}
    return names,members,[np.arange(len(names)-1),np.arange(len(base)),*old,
            singles,include(set(range(709,718))),include(matched|recent),include(recent)]


def independent_distances(table,queries):
    # Compute actual Euclidean distances first and remove the contribution
    # of unpaired lines. This checks cancellation and masks in the issuer.
    missing = (~np.isfinite(table[:,:,0])).astype(float)
    overlap = (1-missing[queries])@(1-missing).T
    penalty = np.where(overlap<3,np.inf,1./overlap.clip(min=1.))
    def distance(values):
        x = np.nan_to_num(values)
        norm = np.sum(np.square(x),axis=2)
        flat = x.reshape(len(x),-1)
        raw = cdist(flat[queries],flat,'sqeuclidean')
        exclusive = norm[queries]@missing.T+missing[queries]@norm.T
        return (raw-exclusive)/(x.shape[2]*np.maximum(1.,overlap))
    profiles = np.arcsinh((table[:,:,:6]-100.)/25.)
    residual = np.arcsinh(table[:,:,6:15]/15.)
    center = distance(profiles[:,:,[1,4]])+distance(residual[:,:,4:5])+penalty
    simple = distance(profiles)+penalty
    return center,simple,simple+distance(residual)


def expose(table,matched,dist,group,line,expected,start):
    """Expand the selected pair identities and calculate line means using sparse records."""
    observed = np.isfinite(table[:,:,0])
    rows = np.argwhere(observed)
    records = pd.DataFrame(table[observed,6:15])
    medians = records.groupby(rows[:,0]).median().reindex(range(len(table))).to_numpy()
    idx = np.searchsorted(np.unique(group),group)
    size = (matched[idx]>=0).sum(1)
    out = np.zeros((len(group),16))
    eligible = size>0
    q,k = np.where(matched[idx]>=0)
    analog = matched[idx[q],k]
    def mean(record,quantity,count):
        return np.bincount(record,weights=quantity,minlength=len(group))/count.clip(min=1)
    out[:,13] = mean(q,dist[idx[q],analog],size)
    chosen = observed[analog,line[q]]
    q,analog = q[chosen],analog[chosen]
    count = np.bincount(q,minlength=len(group))
    raw = table[analog,line[q]]
    change = np.maximum(-60.,np.minimum(60.,raw[:,6:15]-medians[analog]))
    for j in range(9):
        out[:,j] = mean(q,change[:,j],count)
    out[:,9] = np.sqrt(mean(q,np.square(change[:,4]-out[q,4]),count))
    out[:,10] = mean(q,raw[:,15]-expected[q],count)
    out[:,11] = count
    out[:,12] = size
    out[eligible,14] = expected[eligible]-start[eligible]+medians[group[eligible],4]
    out[eligible,15] = np.log(1.+observed.sum(1)[group[eligible]])
    return out


def reconstruct(history,query,grids,start,z):
    n = len(history)
    frame = pd.concat([history,query],ignore_index=True)
    split = folds(history,query)
    np.testing.assert_array_equal(split,z['fold'])
    swap = frame['first'].astype(str)>frame.second.astype(str)
    a,b = frame.dose_a.to_numpy(),frame.dose_b.to_numpy()
    index = pd.MultiIndex.from_arrays([frame.pair,np.where(swap,b,a),np.where(swap,a,b)])
    group,keys = pd.factorize(index,sort=True)
    line,levels = pd.factorize(frame.line,sort=True)
    assert len(set(line[:n]))==len(levels)
    partitions = pd.Series(split).groupby(group)
    assert partitions.nunique().max()==1
    assignment = partitions.first().to_numpy()
    singles = frame[['a0','a1','a2','b0','b1','b2']].to_numpy().reshape(-1,2,3)
    left,right = singles[:,0,:,None],singles[:,1,None,:]
    low = np.minimum(left,right)
    ref = np.where(low<0,low,np.minimum(left,100.)*np.minimum(right,100.)*.01)
    lo,hi = singles[:n].min(1),singles[:n].max(1)
    delta = grids-ref[:n]
    symmetric = np.stack([(delta[:,i,j]+delta[:,j,i])/2 for i in range(3) for j in range(3)],axis=1)
    records = pd.DataFrame(np.column_stack([lo,hi,symmetric,ref[:n,1,1]]))
    medians = records.groupby([group[:n],line[:n]]).median()
    raw = medians.reindex(pd.MultiIndex.from_product([range(len(keys)),range(len(levels))]))
    tensor = raw.to_numpy().reshape(len(keys),len(levels),16)
    focus = np.unique(group[n:])
    np.testing.assert_array_equal(focus,z['focus'])
    center,simple,full = independent_distances(tensor,focus)
    distinct = assignment[focus,None]!=assignment[None,:]
    features = []
    matches = z['neighbors']
    for i,dist in enumerate([center,simple,full,full,full]):
        source = np.full((len(focus),32),-1)
        for j in range(len(focus)):
            eligible = np.flatnonzero(distinct[j]&np.isfinite(dist[j]))
            criterion = np.round(dist[j,eligible],9)*(-1 if i==2 else 1)
            picked = eligible[np.lexsort([eligible,criterion])[:32]]
            source[j,:len(picked)] = picked
        np.testing.assert_array_equal(source,matches[i])
        receiving = line[n:] if i!=3 else (line[n:]+1)%len(levels)
        feature = expose(tensor,source,dist,group[n:],receiving,ref[n:,1,1],start)
        if i==0:
            feature[:,0:4] = feature[:,5:9] = 0.
        features.append(feature)
    change = v.near(features,z['features'])
    donors = np.isfinite(tensor[:,:,15]).sum(1)[group[n:]]
    np.testing.assert_array_equal(donors,z['donors'])
    k,size = features[-1][:,11:13].T
    effective = donors*k/np.maximum(1.,size)
    active = np.sqrt((len(levels)-effective)/(len(levels)-1))<=1./3.
    np.testing.assert_array_equal(active,z['active'])
    return dict(feature_gap=change,history=n,queries=len(query),missing=int((k==0).sum()),
                no_candidates=int((size==0).sum()),high=int(active.sum()),
                changed=int(((donors>=54)&~active).sum()),median_lines=float(np.median(k)))


def inputs(site,phase,path):
    frame = pd.read_pickle(v.original('nci_unmeasured_issued',site+'_masked.pkl'))
    assert frame.loc[frame.newplate,'response'].isna().all()
    source = frame.loc[~frame.newplate]
    if phase=='development':
        labels = source.experiment+'/'+source.plate
        held = labels.map({label:int.from_bytes(hashlib.sha256(
            ('nci-archive-design-'+label).encode()).digest()[:8],'big')%6==0 for label in labels.unique()})
        history = source[~held]
        excluded = set(zip(history.line,history.pair))
        query = source[held & ~np.array([k in excluded for k in zip(source.line,source.pair)])]
    else:
        history,query = source,frame[frame.newplate]
    for keys in [('experiment','plate'),('line','pair')]:
        assert set(history[list(keys)].itertuples(index=False,name=None)).isdisjoint(
            query[list(keys)].itertuples(index=False,name=None))
    wells = ['r'+str(i) for i in range(4)]+['center']+['r'+str(i) for i in range(4,8)]
    assert set(history[wells].to_numpy().ravel()).isdisjoint(query[wells].to_numpy().ravel())
    with np.load(earlier.audit.audit.historical(site,'history')) as f:
        ids = f['ids']
        np.testing.assert_array_equal(ids.reshape(-1,9),source[wells])
        grids = f['growth'][pd.Index(source.center).get_indexer(history.center)]
        np.testing.assert_array_equal(grids[:,1,1],history.response)
    feature = earlier.FEATURE
    original = v.OLD/('nci_replicates_historical_'+feature[:12])/'data'
    ledger = v.checked(original/'historical.sha256',feature)
    pins = {row[66:]:row[:64] for row in ledger.read_text().splitlines()}
    def archive(suffix):
        name = '2026-12-17-nci-replicates/'+site+'_'+phase+suffix
        return v.checked(original/name,pins[name])
    with np.load(archive('.npz')) as z:
        np.testing.assert_array_equal(z['ids'],query.center)
        x = np.hstack((np.load(archive('_base0.npy')),z['starts'].T,
                       np.sort(z['middle'],axis=1)[:,::-1]))
        if phase=='development':
            np.testing.assert_array_equal(z['y'],query.response)
        else:
            assert 'y' not in z
    w = (.5/query.pair.nunique())/query.groupby('pair').pair.transform('size').to_numpy()
    with np.load(path) as z:
        np.testing.assert_array_equal(z['support'],history.center)
        np.testing.assert_array_equal(z['ids'],query.center)
        np.testing.assert_array_equal(x[:,84],z['start'])
        record = reconstruct(history,query,grids,x[:,84],z)
        print('Reconstructed',site,phase,record,flush=True)
        return x,w,query.response.to_numpy(),z['features'],record


def fit(x,y,w,seed):
    """Repeat the registered PyTorch estimation without importing the issuer."""
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    hidden = np.random.default_rng(seed+100)
    dims = [x.shape[1],96,64,48,1]
    layers = []
    for i,j in zip(dims[:-1],dims[1:],strict=True):
        layers.append(nn.Linear(i,j))
        if j>1:
            layers.append(nn.SiLU())
    model = nn.Sequential(*layers)
    adam = torch.optim.AdamW(model.parameters(),lr=.0015)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(adam,T_max=1800,eta_min=.00005)
    loss = nn.SmoothL1Loss(beta=.1)
    a,targets = [torch.as_tensor(t,dtype=torch.float32) for t in (x,y)]
    test = a[len(y):]
    blank = test.clone()
    blank[:,88:] = 0.
    aggregate = np.zeros((2,len(test)))
    for step in range(1800):
        pos = generator.choice(len(y),512,p=w)
        obs = a[pos]
        obs[hidden.random(512)<.35,88:] = 0.
        adam.zero_grad(set_to_none=True)
        loss(model(obs).ravel(),targets[pos]).backward()
        nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.,error_if_nonfinite=True)
        adam.step()
        decay.step()
        if step>=1200 and step%20==19:
            with torch.no_grad():
                for j,q in enumerate([test,blank]):
                    aggregate[j] += model(q).ravel().numpy()
    return aggregate/30.


def refit(files):
    torch.set_num_threads(1)
    cases = [site+'_'+phase for phase in ('development','held') for site in ('FF','FG')]
    x,w,outcomes,z,reports = zip(*(inputs(*key.split('_'),files[key+'.npz']) for key in cases))
    features = np.vstack(x)
    blocks = np.concatenate(z,axis=1)
    weights = np.concatenate(w[:2])
    n = len(weights)
    assert np.isnan(np.concatenate(outcomes[2:])).all()
    y = (np.concatenate(outcomes[:2])-features[:n,84])/10.
    start = features[n:,84]
    with np.load(files['FF.npz']) as left,np.load(files['FG.npz']) as right:
        expected = np.concatenate([left['activation'],right['activation']],axis=2)
        trees = np.vstack([left['values'],right['values']])[:,6:8]
    gaps = []
    for i,block in enumerate(blocks):
        combined = np.hstack([features,block])
        q1,med,q3 = np.percentile(combined[:n],[25,50,75],axis=0)
        a = np.arcsinh((combined-med)/np.maximum(q3-q1,1.))
        x = np.column_stack([a,np.ones(len(a))])
        active = np.mean([fit(x,y,weights,seed) for seed in range(9400,9403)],axis=0)
        gap = dict(neural=v.near(start+10*active,expected[i]))
        if i in (0,4):
            estimates = []
            for seed,(steps,width) in enumerate([(110,15),(160,9)],8850):
                model = HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.05,
                        max_iter=steps,max_leaf_nodes=width,min_samples_leaf=100,l2_regularization=2.,
                        early_stopping=False,random_state=seed)
                model.fit(x[:n],y,sample_weight=weights*n)
                estimates.append(model.predict(x[n:]))
            gap['trees'] = v.near(start+10*np.mean(estimates,axis=0),trees[:,int(i==0)])
        gaps.append(gap)
        print('Refitted',i,gap,flush=True)
    return dict(panels=dict(zip(cases,reports)),calibration=gaps)


def forecast(site,rows,labels,p,files):
    with np.load(files[site+'_held.npz']) as inputs,np.load(files[site+'.npz']) as issued:
        np.testing.assert_array_equal(rows.center,issued['ids'])
        np.testing.assert_array_equal(inputs['donors'],issued['donors'])
        assert issued['names'].tolist()==NAMES
        high = inputs['active']
        prev = p[:,[labels.index('linear979'),labels.index('uncorrected979')]].mean(1)
        anchor = np.where(high,prev,p[:,labels.index('low979')])
        shown,blank = issued['activation'].transpose(1,2,0)
        revised = anchor[:,None]+(shown-blank)/2.
        predictions = np.column_stack([shown[:,-1],blank[:,-1],revised[:,:4],anchor,revised[:,-1]])
        values = issued['values']
        gap = v.near(predictions,values[:,[0,1,2,3,4,5,8,9]])
        return np.column_stack([p,values]),high,dict(gap=gap,median_change=float(
            np.median(abs(values[:,-1]-anchor)))),inputs['donors']


def panel_check(old,saved,report,tags,w,points,best,labels,bank,coverage):
    names,members,groups = bank
    keys = KEYS
    picks = saved['winners']
    assert len(names)==len(points) and saved['names'].tolist()==names
    point_gap = v.near(points,saved['mae'])
    prior_gap = v.near(old['mae'],points[:len(old['mae'])])
    assert old['names'].tolist()==names[:len(old['mae'])]
    assert tags==saved['omissions'].tolist() and len(w)==len(picks)
    fixed_keys = ['previous_winner','expanded_winner']
    fixed = picks[0,[1,0]].tolist()
    for study in ['974L',974,968,956,951,946]:
        fixed_keys.append('previous'+str(study))
        fixed.append(picks[0,2*len(fixed_keys)-3])
    fixed_keys += ['leaderFF','leaderFG','anchor','coverage']
    fixed.extend(names.index(k) for k in ['old231.dose_ordered+geometry951','pair891+pool933',
                                         'no_noise897+raw906',coverage])
    individual = ['nci','recovery','susceptibility897','raw906','heterogeneity906','factors921',
                  'contextual933',*labels[309:335],*earlier.GRID,*labels[663:-1]]
    fixed_keys += individual
    fixed.extend(names.index(k) for k in individual)
    all_keys = keys+fixed_keys
    assert all_keys==list(report['groups'])==saved['groups'].tolist()
    assert len(groups)==len(keys)==best.shape[1]
    return point_gap,prior_gap,fixed,all_keys


def recheck(frame,y,p,labels,saved,prior,report,w,points,best,bank,tags,third,coverage,shared):
    names,members,groups = bank
    point_gap,prior_gap,fixed,keys = panel_check(prior,saved,report,tags,w,points,best,labels,
                                              bank,coverage)
    nd = len(tags)
    def errors(ids):
        return np.column_stack([np.abs(p[:,members[i]].mean(1)-y) for i in ids])
    error = errors(fixed+[-1])
    short = w@error
    gains = np.column_stack([best,short[:,:-1]-short[:,[-1]]])
    gap = v.near(gains,saved['gains'])
    additional = {}
    for i in range(0,len(shared),100):
        batch = shared[i:i+100]
        delta = best[:,[1]]-w@(errors(batch)-error[:,[-1]])
        for j,index in enumerate(batch):
            additional[names[index]] = dict(mae=points[index],**v.descriptive(delta[:,j],nd))
    long = np.vstack([b@error for b in v.sampling(frame,third,32768)])
    contrast = long[:,:-1]-long[:,[-1]]
    long_gap = v.near(contrast,saved['fixed_draws'])
    assert report['draws']==len(w)-nd and report['fixed_draws']==len(long)
    assert report['wells']==len(y) and report['pairs']==frame.pair.nunique()
    assert report['rank']==1+int((saved['mae'][:-1]<saved['mae'][-1]).sum())
    v.near(report['mae'],points[-1])
    for j,(k,i) in enumerate(zip(keys,[*saved['winners'][0],*fixed],strict=True)):
        info = report['groups'][k]
        assert info['winner']==names[i]
        v.near([info['mae'],info['gain'],info['pct'],info['worst_deletion']],
               [points[i],gains[0,j],100*gains[0,j]/points[i],gains[1:nd,j].min()])
        assert info['negative']==int((saved['gains'][1:nd,j]<=0.).sum())
        v.limits(info['ci'],gains[nd:,j])
        if j>=len(groups):
            v.limits(info['fixed_ci'],contrast[:,j-len(groups)])
    result = dict(point_gap=point_gap,prior_gap=prior_gap,contrast_gap=gap,fixed_gap=long_gap,
                  draws=len(w)-nd,fixed_draws=len(long),omissions=nd-1,secondary=additional)
    return result


def replay(key,frame,y,p,labels,scores,previous,coverage,chosen,bank,shared):
    file = key+'.npz'
    with np.load(v.checked(OUT/'scores'/file,scores['files'][file])) as z:
        current = dict(z)
    with np.load(v.checked(parent.OUT/'scores'/file,previous['files'][file])) as z:
        legacy = dict(z)
    third = 'experiment' if key.endswith('experiment') else 'date'
    tags,deleted = v.deletions(frame,third)
    nd = len(tags)
    w = np.empty((nd+2048,len(y)))
    w[:nd] = deleted
    del deleted
    count = nd
    for b in v.sampling(frame,third,2048):
        w[count:count+len(b)] = b
        count += len(b)
    w = w[:count]
    assert tags==legacy['omissions'].tolist()
    names,members,groups = bank
    points,best = parent.recover(frame.pair,y,p,w,members,groups,legacy,current,708)
    checked = recheck(frame,y,p,labels,current,legacy,scores['panels'][key],w,points,best,
                      bank,tags,third,coverage,shared)
    weights = w[0]
    prior_winner = members[current['winners'][0,1]]
    prior_loss = abs(y-p[:,prior_winner].mean(1))
    by_branch = []
    for select in (~chosen,chosen):
        mass = weights*select
        by_branch.append(dict(wells=int(select.sum()),pairs=int(frame.loc[select,'pair'].nunique()),
                              mass=float(mass.sum()),low=float(mass@abs(p[:,700]-y)),
                              start=float(mass@abs(p[:,-2]-y)),nominee=float(mass@abs(p[:,-1]-y)),
                              prior=float(mass@prior_loss)))
    low,high = by_branch
    v.near(low['nominee']+high['nominee'],points[-1])
    v.near(low['prior']+high['prior'],points[current['winners'][0,1]])
    print('Replayed',key,checked['contrast_gap'],flush=True)
    return dict(**checked,branches=by_branch)


def main(issue_pin,score_pin):
    assert __debug__
    root = parent.OUT
    v.checked(root/'SHA256SUMS','964a1536be1f36c492ccb25106127544fc4eaa3f8d0de08433b97eadd654bf7a')
    review = json.loads(v.checked(root/'verification.json',
          '94718b89a5cfc7e726398a0ee699f8ab79cbf3129a7183f8cac1eab453b0283a').read_text())
    assert review['scores']==PRIOR and review['issued']==ISSUED
    v.checked(Path(parent.__file__),review['reviewer'])
    previous = json.loads(v.checked(root/'scores/summary.json',PRIOR).read_text())
    scores = json.loads(v.checked(OUT/'scores/summary.json',score_pin).read_text())
    issuer = json.loads(v.checked(OUT/'issued/issued.json',issue_pin).read_text())
    assert scores['study']==issuer['study']==984 and scores['issued']==issue_pin
    assert scores['previous']==PRIOR and issuer['parent']==ISSUED
    assert scores['outcomes']==v.PINS['nci_unmeasured_scored']
    assert issuer['history']==earlier.audit.audit.ARCHIVE and issuer['plan']==scores['plan']
    v.checked(Path('scripts/systems_growth_neighbors.py'),issuer['code'])
    v.checked(Path('scripts/systems_growth_neighbors_score.py'),scores['code'])
    v.checked(Path('docs/systems_growth_neighbors_plan.md'),issuer['plan'])
    scores_by_site = []
    for site in ('FF','FG'):
        file = site+'_date.npz'
        with np.load(v.checked(OUT/'scores'/file,scores['files'][file])) as z:
            scores_by_site.append(z['mae'])
    shared = v.common_points(*scores_by_site,*(min(x[:74242]) for x in scores_by_site))
    print('Joint point improvements',len(shared),flush=True)
    record = dict(study=984,issued=issue_pin,scores=score_pin,panels={},forecasts={},
                  reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    outputs = {k:v.checked(OUT/'issued'/k,h) for k,h in issuer['files'].items()}
    record['training'] = refit(outputs)
    packets = []
    pin = ISSUED
    for folder in [root/'issued',earlier.OUT/'linked/issued',earlier.OUT/'issued',earlier.audit.OUT/'issued']:
        issued = json.loads(v.checked(folder/'issued.json',pin).read_text())
        packets.append({k:v.checked(folder/k,h) for k,h in issued['files'].items()})
        pin = issued['parent']
    assert pin==earlier.audit.PARENT
    older = earlier.audit.chain(pin)
    for site in ('FG','FF'):
        file = site+'.npz'
        rows = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        labels,p = earlier.audit.estimates(site,rows,older,packets[3])
        for files in [packets[2],packets[1],packets[0]]:
            with np.load(files[file]) as z:
                np.testing.assert_array_equal(rows.center,z['ids'])
                p = np.column_stack([p,z['values']])
                labels.extend(z['names'].tolist())
        p,chosen,check,n = forecast(site,rows,labels,p,outputs)
        record['forecasts'][site] = check
        labels.extend(NAMES)
        bank = registry(labels)
        record['shared'] = [bank[0][i] for i in shared]
        coverage = 'pair891+pool933' if np.median(n)>=30 else 'old231.dose_ordered+geometry951'
        single = rows.pair.isin([k for k,g in rows.groupby('pair') if len(set(g.line))==1]).to_numpy()
        with np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],rows.center)
            y = z['values']
        for view in ('date','experiment','single','multiple'):
            key = site+'_'+view
            keep = {'single':single,'multiple':~single}.get(view,np.ones(len(y),bool))
            record['panels'][key] = replay(key,rows[keep],y[keep],p[keep],labels,scores,
                                          previous,coverage,chosen[keep],bank,shared)
    terms = ['matched','switch984',*NAMES[2:6]]
    for view in ('date','single','multiple'):
        passed = {k:all(g['ci']['0.975'][0]>0 and g['negative']==0
                    for g in (scores['panels'][s+'_'+view]['groups'][k] for s in ('FG','FF')))
                  for k in ('all',*terms)}
        passed['attribution'] = all(passed[k] for k in terms)
        assert passed==scores['passed'][view]
    record['passed'] = scores['passed']
    target = OUT/'verification.json'
    with target.open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')
    print(hashlib.sha256(target.read_bytes()).hexdigest(),flush=True)


if __name__=='__main__':
    main(*sys.argv[1:])
