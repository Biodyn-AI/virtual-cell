"""1012. Independent input grouping, direct NumPy model replay and complete score verification."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from scipy.special import expit
from scripts import systems_growth_absence_verify as pre
from scripts.systems_growth_geometry_verify import historical

v,parent,earlier = pre.v,pre.parent,pre.earlier
OUT = pre.OUT.with_name('2026-12-19-systems-growth-gradients')
ISSUED = '87560e5d6fac7c8056eb5f246617d58dc1af303a76d9d595c4d6660b1631d3bb'
PRIOR = '10c86726f47f85b6bb57bbc685bc8647956f5efaecdcaf470b81e1d9c784af32'
NAMES = ['node1012','flat1012','uncoupled1012','center1012','reverse1012',
         'no_donors1012','no_votes1012','tree1012','no_steps1012','gradients1012']
KEYS = ['all','previous']+['1008_'+k for k in pre.KEYS]+['singles','controls','matched','new_matched']


def registry(labels):
    base,members,old = pre.registry(labels[:-10])
    first = sorted(members[j][0] for j in old[-4])
    members += [(k,) for k in range(769,778)]
    for j in range(768,778):
        members.extend((i,j) for i in first)
        first.append(j)
    members.append((778,))
    names = ['+'.join(labels[i] for i in row) for row in members]
    def include(pool):
        return np.array([j for j,m in enumerate(members) if pool.issuperset(m)])
    seen = set(first)
    singles = np.array([j for j,m in enumerate(members) if len(m)==1 and m[0] in seen])
    matched = {i for j in old[-2] for i in members[j]}|{768}
    recent = set(range(769,778))
    return names,members,[np.arange(len(names)-1),np.arange(len(base)),*old,
            singles,include(recent),include(matched|recent),include(recent)]


def solve(output):
    basis = np.eye(9).reshape(3,3,9)
    rows = np.diff(basis,axis=1).reshape(6,9)
    cols = np.diff(basis,axis=0).reshape(6,9)
    system = np.vstack([np.eye(9),rows,cols])
    return np.linalg.lstsq(system,output.T,rcond=None)[0].T


def network(path,g,n,e):
    with np.load(path) as model:
        weights = {k:a.astype(float) for k,a in model.items()}
    def affine(x,key):
        return x@weights[key+'.weight'].T+weights[key+'.bias']
    def activation(x):
        return x*expit(x)
    latent = activation(affine(activation(affine(g,'global_x.0')),'global_x.2'))
    nodes = activation(latent[:,None,:]+affine(n,'local'))
    nodes = activation(affine(nodes,'hidden.1'))
    h = nodes.reshape(len(g),3,3,32)
    source = np.column_stack([h[:,:,:2].reshape(-1,192),h[:,:2].reshape(-1,192)])
    target = np.column_stack([h[:,:,1:].reshape(-1,192),h[:,1:].reshape(-1,192)])
    joined = np.concatenate([source.reshape(-1,12,32),target.reshape(-1,12,32),e],axis=2)
    inc = affine(activation(affine(joined,'change.0')),'change.2')
    return np.column_stack([affine(nodes,'level')[:,:,0],inc[:,:,0]])


def trees(path,x):
    with np.load(path) as f:
        y = np.full(len(x),f['initial'].item())
        for i in range(140):
            nodes = f[str(i)]
            cursor = np.zeros(len(x),int)
            for _ in range(len(nodes)):
                active = np.flatnonzero(nodes['is_leaf'][cursor]==0)
                if not len(active):
                    break
                rows = nodes[cursor[active]]
                test = x[active,rows['feature_idx']].astype(float)<=rows['num_threshold']
                cursor[active] = np.where(test,rows['left'],rows['right'])
            assert nodes['is_leaf'][cursor].all()
            y += nodes['value'][cursor]
    return y


def block(site,phase,path):
    full = pd.read_pickle(v.original('nci_unmeasured_issued',site+'_masked.pkl'))
    source = full[~full.newplate]
    assert full.loc[full.newplate,'response'].isna().all()
    if phase=='development':
        labels = source.experiment+'/'+source.plate
        held = labels.map({label:int(hashlib.sha256(
                ('nci-archive-design-'+label).encode()).hexdigest()[:16],16)%6==0 for label in labels.unique()})
        hist = source[~held]
        seen = set(zip(hist.line,hist.pair))
        query = source[held & ~np.array([k in seen for k in zip(source.line,source.pair)])]
    else:
        hist,query = source,full[full.newplate]
    for keys in [('experiment','plate'),('line','pair')]:
        assert set(hist[list(keys)].itertuples(index=False,name=None)).isdisjoint(
            query[list(keys)].itertuples(index=False,name=None))
    columns = ['r'+str(i) for i in range(4)]+['center']+['r'+str(i) for i in range(4,8)]
    assert set(hist[columns].to_numpy().ravel()).isdisjoint(query[columns].to_numpy().ravel())
    with np.load(historical(site,'history')) as f:
        np.testing.assert_array_equal(f['ids'].reshape(-1,9),source[columns])
        grids = f['growth']
        np.testing.assert_array_equal(grids[:,1,1],source.response)
    frame = pd.concat([hist,query],ignore_index=True)
    a,b = frame[['first','second']].astype(str).to_numpy().T
    flip = a>b
    def oriented(rows):
        y = grids[pd.Index(source.center).get_indexer(rows.center)]
        reverse = (rows['first'].astype(str)>rows.second.astype(str)).to_numpy()
        y[reverse] = y[reverse].transpose(0,2,1)
        return y.reshape(-1,9)
    x = frame[['a0','a1','a2','b0','b1','b2']].to_numpy(dtype=float)
    x[flip] = x[flip][:,[3,4,5,0,1,2]]
    n = len(hist)
    left,right = frame.dose_a.to_numpy(),frame.dose_b.to_numpy()
    keys = list(zip(np.where(flip,b,a),np.where(flip,a,b),np.where(flip,right,left),np.where(flip,left,right)))
    ids = {key:i for i,key in enumerate(dict.fromkeys(keys))}
    group = np.array([ids[key] for key in keys])
    lo,hi = np.repeat(x[:,:3],3,axis=1),np.tile(x[:,3:],3)
    level = np.minimum(lo,hi)
    combined = np.minimum(100.,lo)*np.minimum(100.,hi)/100.
    combined[level<0.] = level[level<0.]
    y = oriented(hist)
    donor = pd.DataFrame(np.column_stack([y,y-combined[:n]]))
    grouped = donor.groupby([group[:n],hist.line.to_numpy()])
    tab = (grouped.quantile(.5,interpolation='lower')+grouped.quantile(.5,interpolation='higher'))*.5
    lookup = tab.groupby(level=0).indices
    donor_rows = tab.to_numpy().reshape(-1,2,3,3)
    nodes = np.zeros((len(query),9,12))
    edges = np.zeros((len(query),12,2))
    donors = np.zeros(len(query),int)
    for code,ix in pd.Series(group[n:]).groupby(group[n:]).indices.items():
        subset = lookup.get(code,[])
        donors[ix] = len(subset)
        if len(subset)<3:
            continue
        donor = donor_rows[subset]
        d = np.concatenate([np.diff(donor,axis=k).reshape(len(donor),2,6) for k in (3,2)],axis=2)
        edges[ix] = np.arcsinh(np.median(d,axis=0).T/25.)
        mid = np.median(donor[:,0],axis=0).ravel()
        q = np.percentile(donor[:,1].reshape(-1,9),[50,25,75],axis=0)
        nodes[ix,:,8:] = np.arcsinh(np.vstack([100.-mid,q]).T/25.)
    with np.load(path) as z:
        np.testing.assert_array_equal(z['support'],hist.center)
        np.testing.assert_array_equal(z['ids'],query.center)
        np.testing.assert_array_equal(z['singles'],x[n:])
        np.testing.assert_array_equal(z['donors'],donors)
    for j,u in enumerate([lo,hi,level,combined]):
        nodes[:,:,j] = np.arcsinh((100.-u[n:])/25.)
    diff = combined[n:]-combined[n:,[4]]
    nodes[:,:,4] = np.arcsinh(diff/25.)
    nodes[:,:,5],nodes[:,:,6] = [u.ravel() for u in np.mgrid[-1:2,-1:2]]
    nodes[:,:,7] = .25*np.log(1.+donors[:,None])
    targets = oriented(query) if phase=='development' else None
    return nodes,edges,diff,targets


def design(files,packets,older):
    rows,votes,n,singles,y = pre.pre.pre.pre.records(packets[4],older)
    split = earlier.linked_folds(rows)
    estimates = [votes]
    counts = {}
    for label,idx in [('linked',7),('original',8)]:
        held = np.zeros(len(rows),int)
        counts[label] = []
        with np.load(packets[idx]['training.npz']) as fit:
            np.testing.assert_array_equal(rows.center,fit['ids'])
            for k in range(4):
                a,b = (np.flatnonzero(split!=k),np.flatnonzero(split==k)) if idx==7 else earlier.indices(rows,k)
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
    with np.load(packets[3]['training.npz']) as z:
        np.testing.assert_array_equal(z['ids'],rows.center)
        v.near(p,z['p'])
    directory = v.OLD/('nci_replicates_historical_'+earlier.FEATURE[:12])/'data'
    ledger = v.checked(directory/'historical.sha256',earlier.FEATURE)
    pins = {row[66:]:row[:64] for row in ledger.read_text().splitlines()}
    mats,nodes,edges,offsets,goal = [],[],[],[],[]
    for phase in ('development','held'):
        for site in ('FF','FG'):
            panel = site+'_'+phase
            path = '2026-12-17-nci-replicates/'+panel+'_base0.npy'
            mats.append(np.load(v.checked(directory/path,pins[path])))
            local,inc,diff,target = block(site,phase,packets[2][panel+'.npz'])
            nodes.append(local)
            edges.append(inc)
            offsets.append(diff)
            if target is not None:
                goal.append(target)
            print('Source',panel,len(local),flush=True)
    m = len(y)
    x = np.column_stack([np.vstack(mats),p[:,:2],singles[:,::-1],p[:,2:]-p[:,[0]]])
    a,b,c = np.percentile(x[:m],[25,50,75],axis=0)
    x = np.arcsinh((x-b)/np.maximum(c-a,1.))
    ref = p[:,[0]]+np.vstack(offsets)
    target = np.vstack(goal)
    v.near(target[:,4],y)
    count = rows.groupby(['site','pair']).pair.transform('size')
    w = 1./(count*rows.groupby('site').pair.transform('nunique')*2)
    arrays = [x,np.vstack(nodes),np.vstack(edges)]
    gaps = {}
    with np.load(files['training.npz']) as z:
        np.testing.assert_array_equal(z['ids'],rows.center)
        gaps['weights'] = v.near(z['w'],w)
        gaps['reference'] = v.near(ref,z['reference'])
        gaps['target'] = v.near(10.*z['z']+ref[:m],target)
        for k,r in zip(('g','local','edges'),arrays,strict=True):
            actual = z[k]
            # Reordered quantiles, logarithms and different BLAS paths can
            # round differently at a float32 boundary. Compare before rounding.
            np.testing.assert_allclose(r,actual,atol=6.e-8,rtol=6.e-8)
            gaps[k] = float(abs(r-actual).max())
        held = [z[k][m:].astype(float) for k in ('g','local','edges')]
    return dict(gaps=gaps,folds=counts),held,ref[m:],n[m:],singles[m:,1]


def training(files,packets,older):
    report,held,ref,n,high = design(files,packets,older)
    full = ['uncoupled','center','reverse','no_donors','no_votes','no_steps','full']
    output = dict(tree=trees(files['trees.npz'],np.column_stack([a.reshape(len(a),-1) for a in held])))
    gaps = {}
    for mode in full:
        g,x,e = [a.copy() for a in held]
        if mode=='reverse':
            x[:,:,8:] = x[:,::-1,8:].copy()
            e = -e[:,[5,4,3,2,1,0,11,10,9,8,7,6]]
        if mode=='no_donors':
            x[:,:,7:] = 0.
            e[:] = 0.
        if mode=='no_votes':
            g[:,88:] = 0.
        votes = []
        for seed in (10120,10121):
            for step in (900,1050,1200):
                path = files[f'{mode}_{seed}_{step}.npz']
                votes.append(np.vstack([network(path,g[i:i+400],x[i:i+400],e[i:i+400])
                                        for i in range(0,len(g),400)]))
        with np.load(files[mode+'.npz']) as f:
            assert f['trace'].shape==(2,1200) and np.isfinite(f['trace']).all()
            gaps[mode] = v.near(votes,f['votes'].reshape(6,-1,21))
        means = np.mean(votes,axis=0)
        curve = solve(means)
        output[mode] = means[:,4] if mode=='uncoupled' else curve[:,4]
        if mode=='full':
            output['node'] = means[:,4]
            means[:,9:] = 0.
            output['flat'] = solve(means)[:,4]
        print('Replayed',mode,gaps[mode],flush=True)
    report['raw'] = gaps
    model = [name[:-4] for name in NAMES[:-1]]+['full']
    return report,np.column_stack([ref[:,[4]]+10.*np.column_stack([output[k] for k in model]),
                                   ref+10.*curve,high]),n


def forecast(rows,labels,p,file,delta,n):
    with np.load(file) as predictions:
        estimates = predictions['values']
        np.testing.assert_array_equal(rows.center,predictions['ids'])
        np.testing.assert_array_equal(n,predictions['donors'])
        assert predictions['names'].tolist()==NAMES
        v.near(delta[:,-1],predictions['high'])
        surface = v.near(delta[:,10:-1],predictions['surface'])
        gap = v.near(delta[:,:10],estimates)
    p = np.column_stack([p,estimates])
    # Any exact duplicate throughout the bank must also duplicate the first query.
    line = p[0,:-1]
    contenders = np.argwhere(abs(line[:,None]+line[None,:]-2.*p[0,-1])<2.e-10)
    assert all(abs(p[:,i]+p[:,j]-2.*p[:,-1]).max()>=2.e-10 for i,j in contenders)
    return p,delta[:,-1]>110.,dict(gap=gap,surface=surface,duplicates=False)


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
    for study in [1003,998,992,988,984,979,'974L',974,968,956,951,946]:
        fixed_keys.append('winner'+str(study) if study in (1003,998,992,988) else 'previous'+str(study))
        fixed.append(picks[0,2*len(fixed_keys)-3])
    fixed_keys += ['challenger','endpoint','leaderFF','leaderFG','anchor','coverage']
    fixed.extend(names.index(k) for k in ['direct891+grid974','linear979+uncorrected979','old231.dose_ordered+geometry951','pair891+pool933',
                                         'no_noise897+raw906',coverage])
    individual = ['nci','recovery','susceptibility897','raw906','heterogeneity906','factors921',
                  'contextual933',*labels[309:335],*earlier.GRID,*labels[663:-1]]
    fixed_keys += individual
    fixed.extend(names.index(k) for k in individual)
    all_keys = keys+fixed_keys
    assert all_keys==list(report['groups'])==saved['groups'].tolist()
    assert len(groups)==len(keys)==best.shape[1]
    return point_gap,prior_gap,fixed,all_keys


def leader_change(gains,nd):
    # Descriptive only. Hold the expanded point leader fixed on all draws.
    delta = gains[:,0]-gains[:,1]
    return dict(point=float(delta[0]),worst=float(delta[1:nd].min()),
                nonpositive=int((delta[1:nd]<=0.).sum()),
                interval=np.quantile(delta[nd:],[.0125,.9875]).tolist())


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
                  draws=len(w)-nd,fixed_draws=len(long),omissions=nd-1,secondary=additional,
                  posthoc=leader_change(gains[:,[keys.index('previous'),keys.index('expanded_winner')]],nd))
    return result


def replay(key,frame,y,p,labels,scores,previous,coverage,chosen,bank,shared):
    file = key+'.npz'
    with np.load(v.checked(OUT/'scores'/file,scores['files'][file])) as z:
        current = dict(z)
    with np.load(v.checked(pre.OUT/'scores'/file,previous['files'][file])) as z:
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
    points,best = parent.recover(frame.pair,y,p,w,members,groups,legacy,current,768)
    checked = recheck(frame,y,p,labels,current,legacy,scores['panels'][key],w,points,best,
                      bank,tags,third,coverage,shared)
    weights = w[0]
    prior_winner = members[current['winners'][0,1]]
    start = p[:,labels.index('copula998')]
    losses = dict(nominee=abs(y-p[:,-1]),prior=abs(y-p[:,prior_winner].mean(1)),
                  copula=abs(y-start),node=abs(y-p[:,labels.index('node1012')]),
                  movement=abs(p[:,-1]-start))
    parts = {}
    for label,mask in [('ordinary',~chosen),('high',chosen),('all',np.ones(len(y),bool))]:
        mass = weights*mask
        parts[label] = dict(wells=int(mask.sum()),mass=float(mass.sum()),
                     **{k:float(mass@x) for k,x in losses.items()})
    for k,index in [('nominee',-1),('prior',current['winners'][0,1]),('copula',names.index('copula998')),
                    ('node',names.index('node1012'))]:
        v.near(parts['high'][k]+parts['ordinary'][k],points[index])
    for k in losses:
        v.near(parts['high'][k]+parts['ordinary'][k],parts['all'][k])
    print('Replayed',key,checked['contrast_gap'],flush=True)
    return dict(**checked,parts=parts)


def main(issue_pin,score_pin):
    assert __debug__
    root = pre.OUT
    v.checked(root/'SHA256SUMS','713a50d8e0955225feff8b90ce8e1ede67a76b795fc95eb0075e7d2799c159e5')
    review = json.loads(v.checked(root/'verification.json',
          '394eb5daebb4944dd0f70be8d6361c08afd6e35e0dfab3e5227275ab8639c48e').read_text())
    assert review['scores']==PRIOR and review['issued']==ISSUED
    v.checked(Path(pre.__file__),review['reviewer'])
    previous = json.loads(v.checked(root/'scores/summary.json',PRIOR).read_text())
    scores = json.loads(v.checked(OUT/'scores/summary.json',score_pin).read_text())
    issuer = json.loads(v.checked(OUT/'issued/issued.json',issue_pin).read_text())
    assert scores['study']==issuer['study']==1012 and scores['issued']==issue_pin
    assert issuer['duplicate']=={'FF':False,'FG':False}
    assert scores['previous']==PRIOR and issuer['parent']==ISSUED
    assert scores['outcomes']==v.PINS['nci_unmeasured_scored']
    assert issuer['history']==earlier.audit.audit.ARCHIVE and issuer['plan']==scores['plan']
    v.checked(Path('scripts/systems_growth_gradients.py'),issuer['code'])
    v.checked(Path('scripts/systems_growth_gradients_score.py'),scores['code'])
    v.checked(Path('docs/systems_growth_gradients_plan.md'),issuer['plan'])
    scores_by_site = []
    for site in ('FF','FG'):
        file = site+'_date.npz'
        with np.load(v.checked(OUT/'scores'/file,scores['files'][file])) as z:
            scores_by_site.append(z['mae'])
    shared = v.common_points(*scores_by_site,*(min(x[:99112]) for x in scores_by_site))
    print('Joint point improvements',len(shared),flush=True)
    record = dict(study=1012,issued=issue_pin,scores=score_pin,panels={},forecasts={},
                  reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    outputs = {k:v.checked(OUT/'issued'/k,h) for k,h in issuer['files'].items()}
    packets = []
    pin = ISSUED
    for folder in [root/'issued',pre.pre.OUT/'issued',pre.pre.pre.OUT/'issued',pre.pre.pre.pre.OUT/'issued',pre.pre.pre.pre.pre.OUT/'issued',pre.pre.pre.pre.pre.pre.OUT/'issued',parent.OUT/'issued',earlier.OUT/'linked/issued',earlier.OUT/'issued',earlier.audit.OUT/'issued']:
        issued = json.loads(v.checked(folder/'issued.json',pin).read_text())
        packets.append({k:v.checked(folder/k,h) for k,h in issued['files'].items()})
        pin = issued['parent']
    assert pin==earlier.audit.PARENT
    older = earlier.audit.chain(pin)
    summary,delta,counts = training(outputs,packets,older)
    record['training'] = summary
    for site in ('FG','FF'):
        file = site+'.npz'
        rows = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        labels,p = earlier.audit.estimates(site,rows,older,packets[9])
        for files in reversed(packets[:9]):
            with np.load(files[file]) as z:
                np.testing.assert_array_equal(rows.center,z['ids'])
                p = np.column_stack([p,z['values']])
                labels.extend(z['names'].tolist())
        segment = slice(0,11187) if site=='FF' else slice(11187,None)
        n = counts[segment]
        p,chosen,check = forecast(rows,labels,p,outputs[file],delta[segment],n)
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
    terms = ['matched','node1012','flat1012','uncoupled1012','center1012','no_steps1012']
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
