"""974. Refit all starting forecasts, check equations and repeat all competitions."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingRegressor
from scripts import systems_growth_edges_verify as audit

v,context = audit.v,audit.context
GRID = audit.GRID
OUT = audit.OUT.with_name('2026-12-19-systems-growth-consensus')
PARENT = 'b5d16da4a70dbcef49dac62d84aa06613e975b4f6294929f95891c78b7c2ca3b'
SCORE = '83a426028d5b9dd04908e4ebfff92dbca4a12734c0bc17dc758d13f195a4fb38'
FEATURE = '7ba4c62bd2ef9cce481d04be2051872325e17670f7ec373d8a6e1061fdaba5d5'
KEYS = ['all','previous']+['968_'+k for k in audit.KEYS]+['singles','controls','matched','new_matched']
NAMES = ['core974','grid974','boost974','mean974','pooled974','no_context974',
         'no_experts974','direct974','consensus974']


def field(labels):
    base_names,members,earlier = audit.field(labels[:682])
    eligible = [m[0] for m in members if len(m)==1 and
                (m[0]<335 or labels[m[0]] in GRID or 663<=m[0]<681)]
    assert len(eligible)==357
    members.extend((i,) for i in range(682,690))
    for j in range(681,690):
        members.extend((i,j) for i in eligible+list(range(681,j)))
    members.append((690,))
    names = ['+'.join(labels[i] for i in m) for m in members]
    def include(pool):
        return np.array([j for j,m in enumerate(members) if pool.issuperset(m)])
    seen = set(eligible+list(range(681,690)))
    singles = np.array([j for j,m in enumerate(members) if len(m)==1 and m[0] in seen])
    matched = set(i for j in earlier[-2] for i in members[j])
    assert len(matched)==17
    new = {labels.index(k) for k in NAMES[1:-1]}
    return names,members,[np.arange(len(names)-1),np.arange(len(base_names)),*earlier,
            singles,include(set(range(682,690))),include(matched|{681}|new),include(new)]


def indices(frame,k):
    hashed = [int.from_bytes(hashlib.sha256(b'974/'+p.encode()).digest()[:8],'big')%4
              for p in frame.pair]
    test = np.array(hashed)==k
    tags = list(zip(frame.site,frame.experiment,frame.plate))
    remove = {tags[i] for i in np.flatnonzero(test)}
    return np.array([i for i,tag in enumerate(tags) if tag not in remove]),np.flatnonzero(test)


def features(start,single,historical,experts):
    a,b,c = experts.T
    low,high = single.T
    mean = experts.mean(1)
    clip = lambda x:np.maximum(-2.,np.minimum(x,2.))
    basic = [clip(t) for t in (np.ones_like(a),(start-65)/35,(start-95)/10,
             (low-65)/35,(high-100)/20,(high>110).astype(float))]
    cross = [clip(term)*basic[k] for k in (0,1,2,5)
             for term in ((a-b)/5,(c-b)/5,(mean-start)/5)]
    history = [clip(term)*basic[k] for k in (0,1) for term in historical.T]
    return clip(np.array(basic+cross+history).T)


def fit(a,q,y,w,seed,steps=(900,1050,1200)):
    # Same PyTorch solver and minibatch stream. No imports from the training module.
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    dims = [a.shape[1],96,64,48,1]
    layers = []
    for i,j in zip(dims[:-1],dims[1:],strict=True):
        layers.append(nn.Linear(i,j))
        if j>1:
            layers.append(nn.SiLU())
    model = nn.Sequential(*layers)
    adam = torch.optim.AdamW(model.parameters(),lr=.0015)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(adam,T_max=max(steps),eta_min=.00005)
    loss = nn.SmoothL1Loss(beta=.1)
    x,targets,test = [torch.as_tensor(t,dtype=torch.float32) for t in (a,y,q)]
    aggregate = np.zeros(len(q))
    for step in range(1,1+max(steps)):
        draw = generator.choice(len(y),size=512,replace=True,p=w)
        adam.zero_grad(set_to_none=True)
        loss(model(x[draw]).flatten(),targets[draw]).backward()
        nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.)
        adam.step()
        decay.step()
        if step in steps:
            with torch.no_grad():
                aggregate += model(test).flatten().numpy()
    return aggregate/len(steps)


def derivatives(z,errors,w,site,robust,beta):
    # Derive the Hessian as mean curvature plus the covariance of group gradients.
    shift = z@beta
    r = errors+shift[:,None]
    length = np.hypot(1.,r)
    excess = length-np.hypot(1.,errors)
    by_site = [2.*w*flag for flag in (~site,site)]
    changes = np.concatenate([p@excess for p in by_site])
    gradients = np.vstack([(p[:,None]*(r/length)).T@z for p in by_site])
    weights = np.exp((changes-changes.max())/.02) if robust else np.ones(8)
    weights /= weights.sum()
    g = weights@gradients
    curvature = np.column_stack(by_site)@weights.reshape(2,4)
    h = z.T@(((curvature/length**3).sum(1)+.04*w)[:,None]*z)
    h += .06*np.eye(len(beta))
    if robust:
        h += (gradients-g).T@(weights[:,None]*(gradients-g))/.02
    return g+.06*beta+.04*((w*shift)@z),h,changes


def stationarity(z,errors,beta,w,site):
    maximum,gap = 0.,0.
    records = []
    for j,keep in enumerate([np.arange(34),np.arange(18),np.r_[0:6,18:34],np.arange(34)]):
        assert np.all(beta[j,np.setdiff1d(np.arange(34),keep)]==0)
        inputs = z[:,keep],errors,w,site,j!=0
        gradient,_,changes = derivatives(*inputs,beta[j,keep])
        maximum = max(maximum,float(abs(gradient).max()))
        assert maximum<1.e-7
        # Independently solve the positive-definite stationary equations.
        t = np.zeros(len(keep))
        for _ in range(50):
            g,h,_ = derivatives(*inputs,t)
            if np.linalg.norm(g)<1.e-9:
                break
            step = np.linalg.solve(h,g)
            for k in range(20):
                proposed = t-step/2.**k
                if np.linalg.norm(derivatives(*inputs,proposed)[0])<np.linalg.norm(g):
                    t = proposed
                    break
            else:
                raise ValueError('Newton step failed')
        assert np.linalg.norm(g)<1.e-9
        gap = max(gap,float(abs(t-beta[j,keep]).max()))
        assert gap<2.e-6
        records.append(changes.reshape(2,4).tolist())
    return dict(max_gradient=maximum,maximum_refit_gap=gap,changes=records)


LINKED_KEYS = ['all','previous']+['974_'+k for k in KEYS]+['singles','controls','matched','new_matched']


def expanded(labels):
    base,members,earlier = field(labels[:691])
    first = [members[i][0] for i in earlier[-4]]
    assert sorted(first)==first and len(first)==366
    members.extend((i,) for i in range(691,699))
    for j in range(690,699):
        members.extend((i,j) for i in first+list(range(690,j)))
    members.append((699,))
    names = ['+'.join(labels[i] for i in row) for row in members]
    def include(pool):
        return np.array([j for j,m in enumerate(members) if pool.issuperset(m)])
    seen = set(first+list(range(690,699)))
    singles = np.array([j for j,row in enumerate(members) if len(row)==1 and row[0] in seen])
    matched = set(i for j in earlier[-2] for i in members[j])
    assert len(matched)==25
    new = {labels.index(k+'L') for k in NAMES[1:-1]}
    return names,members,[np.arange(len(names)-1),np.arange(len(base)),*earlier,
            singles,include(set(range(691,699))),include(matched|{690}|new),include(new)]


def linked_folds(rows):
    # Union rows with either identifier in common, independent of graph indexing.
    parent = list(range(len(rows)))
    def root(i):
        while parent[i]!=i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for series in (rows.pair,zip(rows.site,rows.experiment,rows.plate)):
        previous = {}
        for i,k in enumerate(series):
            a,b = root(i),root(previous.setdefault(k,i))
            parent[max(a,b)] = min(a,b)
    components = {}
    for i in range(len(rows)):
        components.setdefault(root(i),[]).append(i)
    assignment = np.full(len(rows),-1)
    sizes = [0]*4
    for block in sorted(components.values(),key=len,reverse=True):
        fold = sizes.index(min(sizes))
        sizes[fold] += len(block)
        assignment[block] = fold
    return assignment


def design_inputs(older):
    # Read the signed 392 predictors directly using their release ledger.
    original = v.OLD/('nci_replicates_historical_'+FEATURE[:12])/'data'
    ledger = v.checked(original/'historical.sha256',FEATURE)
    pins = {row[66:]:row[:64] for row in ledger.read_text().splitlines()}
    frames,raw,singles,extra,targets,heads = [],[],[],[],[],[]
    anchors = {}
    for s in ('FF','FG'):
        frame = pd.read_pickle(v.original('nci_unmeasured_issued',s+'_masked.pkl')).set_index('center',drop=False)
        assert frame.loc[frame.newplate,'response'].isna().all()
        histories = []
        for phase in ('development','held'):
            key = s+'_'+phase+'.npz'
            table = pd.read_csv(v.original('nci_unmeasured_issued',phase+'/'+s+'_roster.csv.gz')).assign(site=s)
            query = frame.loc[table.center]
            assert (query.newplate==(phase=='held')).all()
            histories.append(query)
            def archive(name):
                path = '2026-12-17-nci-replicates/'+s+'_'+phase+name
                return v.checked(original/path,pins[path])
            with np.load(archive('.npz')) as z:
                np.testing.assert_array_equal(z['ids'],table.center)
                x = np.hstack((np.load(archive('_base0.npy')),z['starts'].T,
                               np.sort(z['middle'],axis=1)[:,::-1]))
                if phase=='development':
                    np.testing.assert_array_equal(query.response,z['y'])
                    target = (z['y']-x[:,84])/10.
                else:
                    assert 'y' not in z
            assert x.shape==(len(table),88)
            with np.load(v.original('nci_unmeasured_issued',phase+'/'+s+'_inputs.npz')) as z:
                np.testing.assert_array_equal(z['ids'],query.center)
                support = frame.loc[z['training_ids']]
                np.testing.assert_array_equal(z['y'],support.response)
            for cols in [['line','pair'],['experiment','plate']]:
                assert set(map(tuple,support[cols].values)).isdisjoint(map(tuple,query[cols].values))
            wells = ['center']+['r'+str(j) for j in range(8)]
            assert set(support[wells].values.ravel()).isdisjoint(query[wells].values.ravel())
            positions = []
            for study in (891,951,956,968):
                path,record = older[study]
                with np.load(v.checked(path/key,record['files'][key])) as block:
                    np.testing.assert_array_equal(block['support'],support.center)
                    np.testing.assert_array_equal(block['ids'],query.center)
                    if study==891:
                        pair = block['pair']
                    else:
                        np.testing.assert_array_equal(block['start'],x[:,84])
                        if study==951:
                            donors = block['donors']
                        np.testing.assert_array_equal(donors,block['donors'])
                        positions.append(block['features'][4])
            h,c,e = positions
            signals = np.column_stack([h[:,2],h[:,1],c[:,4],c[:,3],e[:,10],e[:,1],e[:,6]])/10.
            if phase=='held':
                anchors[s] = 'pair891+pool933' if np.median(donors)>=30 else 'old231.dose_ordered+geometry951'
            # Stash features in a separate phase order, then sort at the end.
            frames.append(table)
            raw.append(np.hstack([x,pair,h,c,e]))
            heads.append(88+pair.shape[1])
            extra.append(np.column_stack([signals,np.log1p(donors)-3.]))
            singles.append(np.sort(query[['a1','b1']].to_numpy(),axis=1))
            if phase=='development':
                targets.append(target)
        assert set(histories[0].center).isdisjoint(histories[1].center)
    assert len(set(heads))==1
    def phase_order(rows):
        return np.vstack([rows[k] for k in (0,2,1,3)])
    dev = pd.concat(frames[::2],ignore_index=True)
    return (dev,phase_order(raw),phase_order(singles),phase_order(extra),np.concatenate(targets),
            heads[0],anchors)


def training(design,verified,linked):
    frame,x,single,historical,target,width,anchors = design
    n = len(frame)
    with np.load(verified['training.npz']) as f:
        np.testing.assert_array_equal(f['ids'],frame.center)
        beta,ref = f['beta'],f['pred']
        receiving,reference_design = f['receiving'],f['features']
        fold = linked_folds(frame) if linked else None
        folds = [indices(frame,k) if fold is None else
                 (np.flatnonzero(fold!=k),np.flatnonzero(fold==k)) for k in range(4)]
        for k,(a,b) in enumerate(folds):
            np.testing.assert_array_equal(f['train'+str(k)],a)
            np.testing.assert_array_equal(f['validation'+str(k)],b)
    def mass(frame):
        pairs = frame.groupby('site').pair.transform('nunique').to_numpy()
        repeats = frame.groupby(['site','pair']).pair.transform(len).to_numpy()
        return .5/(pairs*repeats)
    verified_rows = []
    for k,(a,b) in enumerate(folds):
        train,test = frame.iloc[a],frame.iloc[b]
        assert set(train.pair).isdisjoint(test.pair)
        assert set(zip(train.site,train.experiment,train.plate)).isdisjoint(zip(test.site,test.experiment,test.plate))
        weights = mass(train)
        q = np.r_[b,n:len(x)]
        lower,center,upper = np.percentile(x[a],[25,50,75],axis=0)
        data = np.arcsinh((x-center)/np.maximum(upper-lower,1.))
        # Refitting uses the pinned libraries and seeds on the independently rebuilt rows.
        predictions = []
        for num in (width,x.shape[1]):
            draws = [fit(data[a,:num],data[q,:num],target[a],weights,j) for j in [9740,9741]]
            predictions.append((draws[0]+draws[1])/2.)
        tree = HistGradientBoostingRegressor(max_iter=130,loss='absolute_error',learning_rate=.05,
            max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=2.,early_stopping=False,random_state=9742)
        tree.fit(data[a],target[a],sample_weight=weights*len(a))
        predictions.append(tree.predict(data[q]))
        fitted = x[q,84,None]+np.array(predictions).T*10
        gap = v.near(fitted,np.vstack([ref[b],receiving[k]]))
        verified_rows.append(dict(training=len(a),validation=len(b),by_site=train.site.value_counts().to_dict(),gap=gap))
        print('Refit linked' if linked else 'Refit primary',k,gap,flush=True)
    v.near(receiving.mean(0),ref[n:])
    z = features(x[:,84],single,historical,ref)
    gap = v.near(reference_design,z)
    reference = np.column_stack([ref,ref.mean(1)])
    errors = reference[:n]-(10.*target[:,None]+x[:n,[84]])
    second = stationarity(z[:n],errors,beta,mass(frame),frame.site.eq('FG').to_numpy())
    movements = z[n:]@beta.T
    changes = {}
    for s,idx in [('FF',slice(0,11187)),('FG',slice(11187,None))]:
        changes[s] = np.percentile(movements[idx,-1],[10,50,90]).tolist()
    record = dict(folds=verified_rows,feature_gap=gap,corrections=changes,**second)
    return reference[n:],movements,anchors,record


def compare(short,long,nd,new,earlier):
    gain = short[:,earlier]-short[:,new]
    extended = long[:,earlier]-long[:,new]
    return dict(gain=float(gain[0]),interval97_5=np.percentile(extended,[1.25,98.75]).tolist(),
                short_interval97_5=np.percentile(gain[nd:],[1.25,98.75]).tolist(),
                omissions_positive=int((gain[1:nd]>0.).sum()),minimum=float(gain[1:nd].min()))


def panel_check(old,saved,report,tags,w,points,best,labels,bank,coverage,linked):
    names,members,groups = bank
    keys = LINKED_KEYS if linked else KEYS
    picks = saved['winners']
    assert len(names)==len(points) and saved['names'].tolist()==names
    point_gap = v.near(points,saved['mae'])
    prior_gap = v.near(old['mae'],points[:len(old['mae'])])
    assert old['names'].tolist()==names[:len(old['mae'])]
    assert tags==saved['omissions'].tolist() and len(w)==len(picks)
    fixed_keys = ['previous_winner','expanded_winner']
    fixed = picks[0,[1,0]].tolist()
    for study in ([968,956,951,946] if linked else [956,951,946]):
        fixed_keys.append('previous'+str(study))
        fixed.append(picks[0,2*len(fixed_keys)-3])
    fixed_keys += ['leaderFF','leaderFG','anchor','coverage']
    fixed.extend(names.index(k) for k in ['old231.dose_ordered+geometry951','pair891+pool933',
                                         'no_noise897+raw906',coverage])
    individual = ['nci','recovery','susceptibility897','raw906','heterogeneity906','factors921',
                  'contextual933',*labels[309:335],*GRID,*labels[663:-1]]
    fixed_keys += individual
    fixed.extend(names.index(k) for k in individual)
    all_keys = keys+fixed_keys
    assert all_keys==list(report['groups'])==saved['groups'].tolist()
    assert len(groups)==len(keys)==best.shape[1]
    return point_gap,prior_gap,fixed,all_keys


def recheck(frame,y,p,labels,saved,prior,report,w,points,best,bank,tags,third,coverage,shared,linked):
    names,members,groups = bank
    point_gap,prior_gap,fixed,keys = panel_check(prior,saved,report,tags,w,points,best,labels,
                                              bank,coverage,linked)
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
    if linked:
        position = keys[len(groups):].index
        result['versus_hash'] = {k:compare(short,long,nd,position(k+'L') if k!=NAMES[-1] else -1,position(k))
                                 for k in NAMES}
    return result


def replay(key,frame,y,p,labels,reports,shared,coverage):
    packets = []
    for folder,scores in zip((audit.OUT,OUT,OUT/'linked'),reports,strict=True):
        file = key+'.npz'
        with np.load(v.checked(folder/'scores'/file,scores['files'][file])) as f:
            packets.append(dict(f))
    primary,sensitivity = field(labels[:691]),expanded(labels)
    assert sensitivity[0][:67483]==primary[0] and len(sensitivity[0])==70822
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
    # The enlarged competition includes every primary group verbatim.
    points,best = context.prior.reselect(frame.pair,y,p,w,sensitivity[1],sensitivity[2],packets[2]['winners'])
    old = best[:,2:2+len(KEYS)]
    original_picks = packets[1]['winners']
    full_picks = packets[2]['winners'][:,2:2+len(KEYS)]
    # Allow exactly tied forecasts with different labels, checking each such choice.
    for j,g in enumerate(primary[2]):
        assert np.isin(original_picks[:,j],g).all()
        for i in np.flatnonzero(original_picks[:,j]!=full_picks[:,j]):
            row = primary[1][original_picks[i,j]]
            v.near(old[i,j],w[i]@(abs(y-p[:,row].mean(1))-abs(y-p[:,-1])))
    before = old+(w@(abs(y-p[:,-1])-abs(y-p[:,690])))[:,None]
    a = recheck(frame,y,p[:,:691],labels[:691],packets[1],packets[0],reports[1]['panels'][key],
                w,points[:67483],before,primary,tags,third,coverage,shared[0],False)
    b = recheck(frame,y,p,labels,packets[2],packets[1],reports[2]['panels'][key],
                w,points,best,sensitivity,tags,third,coverage,shared[1],True)
    print('Replayed both',key,flush=True)
    return a,b


def decision(panels,linked):
    suffix = '974L' if linked else '974'
    terms = ['coverage','pooled'+suffix,'no_context'+suffix,'no_experts'+suffix,'matched']
    passed = {}
    for view in ('date','single','multiple'):
        current = {k:all(g['ci']['0.975'][0]>0 and g['negative']==0
                    for g in (panels[s+'_'+view]['groups'][k] for s in ('FG','FF')))
                   for k in ('all',*terms)}
        current['attribution'] = all(current[k] for k in terms)
        passed[view] = current
    return passed


def authenticate(issue_pin,score_pin,parent,old,linked):
    folder = OUT/'linked' if linked else OUT
    prefix = 'systems_growth_consensus'+('_linked' if linked else '')
    scores = json.loads(v.checked(folder/'scores/summary.json',score_pin).read_text())
    issued = json.loads(v.checked(folder/'issued/issued.json',issue_pin).read_text())
    assert issued['study']==scores['study']==('974L' if linked else 974)
    assert scores['issued']==issue_pin and scores['previous']==old
    assert issued['parent']==parent and issued['plan']==scores['plan']
    assert issued['history']==audit.audit.ARCHIVE and scores['outcomes']==v.PINS['nci_unmeasured_scored']
    v.checked(Path('scripts/'+prefix+'.py'),issued['code'])
    v.checked(Path('scripts/'+prefix+'_score.py'),scores['code'])
    v.checked(Path('docs/'+prefix+'_plan.md'),issued['plan'])
    verified = {k:v.checked(folder/'issued'/k,h) for k,h in issued['files'].items()}
    limits,values = [],[]
    for site in ('FF','FG'):
        key = site+'_date'
        filename = key+'.npz'
        with np.load(v.checked(folder/'scores'/filename,scores['files'][filename])) as f:
            values.append(f['mae'])
            names = f['names'].tolist()
        limits.append(scores['panels'][key]['groups']['previous']['mae'])
    shared = v.common_points(*values,*limits)
    print('Joint point improvements',linked,len(shared),flush=True)
    record = dict(study=issued['study'],issued=issue_pin,scores=score_pin,shared=[names[i] for i in shared],
                  panels={},reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return scores,verified,shared,record


def verify_outputs(rows,site,p,labels,saved,pred,linked):
    ref,movement,coverage,record = pred
    ids = slice(0,11187) if site=='FF' else slice(11187,None)
    a = p[:,[labels.index(k) for k in coverage[site].split('+')]].mean(1)
    expected = np.column_stack([ref[ids],a[:,None]+movement[ids,:3],
                                ref[ids,-1]+movement[ids,-1],a+movement[ids,-1]])
    with np.load(saved[site+'.npz']) as f:
        np.testing.assert_array_equal(f['ids'],rows.center)
        assert f['names'].tolist()==[k+('L' if linked else '') for k in NAMES]
        v.near(a,f['anchor'])
        record['forecast_gap_'+site] = v.near(expected,f['values'])
        return np.column_stack([p,f['values']]),labels+f['names'].tolist()


def main(pin_a,score_a,pin_b,score_b):
    torch.set_num_threads(1)
    assert __debug__ and pin_a=='8540ede73508a1d5d2671521f279fba826b15da130923db08479f4833a23f195' and pin_b=='ab178f7548f7f79f700df67eb903baef5ecf2ba7d058c6875e8e9eb7126694b4'
    v.checked(Path(audit.__file__),'1d270c2ae62da6fd702e7a98b1c5c51085e5bd68c1d41e1ff033c71a547254c9')
    v.checked(Path(context.prior.__file__),'156f5e0d29f7be660147529719c992364c4375d60abcdefb29749db317233b5b')
    v.checked(Path(v.__file__),'4d83c1a75611bb816071d067abef61a09903a27130f53e6d79c8571690f50e04')
    prior = json.loads(v.checked(audit.OUT/'scores/summary.json',SCORE).read_text())
    folder = audit.OUT/'issued'
    parent = json.loads(v.checked(folder/'issued.json',PARENT).read_text())
    assert prior['issued']==PARENT and parent['parent']==audit.PARENT
    older = audit.chain(audit.PARENT)
    historical = {r['study']:(p,r) for p,r in [(folder,parent),*older]}
    previous = {k:v.checked(folder/k,h) for k,h in parent['files'].items()}
    reports,files,shared,records = zip(authenticate(pin_a,score_a,PARENT,SCORE,False),
                                     authenticate(pin_b,score_b,pin_a,score_a,True),strict=True)
    design = design_inputs(historical)
    forecasts = [training(design,f,bool(i)) for i,f in enumerate(files)]
    del design
    for site in ('FG','FF'):
        rows = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        labels,p = audit.estimates(site,rows,older,previous)
        for i in (0,1):
            p,labels = verify_outputs(rows,site,p,labels,files[i],forecasts[i],bool(i))
        coverage = forecasts[0][2][site]
        single = rows.pair.isin([k for k,g in rows.groupby('pair') if len(set(g.line))==1]).to_numpy()
        with np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],rows.center)
            y = z['values']
        for view in ('date','experiment','single','multiple'):
            key = site+'_'+view
            keep = {'single':single,'multiple':~single}.get(view,np.ones(len(y),bool))
            a,b = replay(key,rows[keep],y[keep],p[keep],labels,[prior,*reports],shared,coverage)
            records[0]['panels'][key] = a
            records[1]['panels'][key] = b
    for i,record in enumerate(records):
        record['training'] = forecasts[i][-1]
        record['passed'] = decision(reports[i]['panels'],bool(i))
        assert record['passed']==reports[i]['passed']
        path = (OUT/'linked' if i else OUT)/'verification.json'
        with path.open('x') as out:
            json.dump(record,out,indent=2,allow_nan=False)
            out.write('\n')
        print(hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)


if __name__=='__main__':
    main(*sys.argv[1:])
