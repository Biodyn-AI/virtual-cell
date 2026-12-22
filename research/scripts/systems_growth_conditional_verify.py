"""1033. Rebuild historical inputs, use Cholesky solves, and replay every paired contrast."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from scipy.special import expit
from scripts import systems_growth_bridge_verify as pre
from scripts import systems_growth_bridge_bound as diagnostic
from scripts.systems_growth_calibration_verify import records
from scripts.systems_growth_gradients_verify import trees
from scripts.systems_growth_geometry_verify import historical

v,parent,earlier = pre.v,pre.parent,pre.earlier
OUT = pre.OUT.with_name('2026-12-19-systems-growth-conditional')
ISSUED = '918d71a15832a68a8bd60505217f0c7eece65073045aa405f16ac2fa015971d2'
PRIOR = 'e6054cb60344939b1440d14d5063b815f093d0870f131bcf47d584f11534ae99'
NAMES = ['nopair1033','center1033','displaced1033','isotropic1033','static1033',
         'ridge1033','tree1033','quadratic1033','linked1033','conditional1033']
KEYS = ['all','previous']+['1026_'+k for k in pre.KEYS]+['singles','controls','matched','new_matched']
CONDITIONS = ('full','nopair','displaced','center','isotropic')


def align(frame,growth):
    """Align the agent columns and rotate each historical grid on reversed records."""
    n = len(growth)
    a,b = frame['first'].astype(str).to_numpy(),frame.second.astype(str).to_numpy()
    swap = a>b
    left,right = frame.dose_a.to_numpy(),frame.dose_b.to_numpy()
    group = pd.factorize(pd.MultiIndex.from_arrays([np.where(swap,b,a),np.where(swap,a,b),
                 np.where(swap,right,left),np.where(swap,left,right)]))[0]
    x = frame[['a0','a1','a2','b0','b1','b2']].to_numpy(dtype=float,copy=True)
    x[swap] = x[swap][:,[3,4,5,0,1,2]]
    g = growth.copy()
    g[swap[:n]] = g[swap[:n]].swapaxes(1,2)
    profiles = pd.DataFrame(np.column_stack([x[:n],g.reshape(-1,9)]))
    profile = profiles.groupby([group[:n],frame.line.to_numpy()[:n]]).median()
    assert set(zip(group[n:],frame.line.iloc[n:])).isdisjoint(profile.index)
    return profile.to_numpy(),profile.index.get_level_values(0).to_numpy(),x[n:],group[n:]


def mlp(inputs,state,prefix,layers):
    x = inputs
    for layer in range(layers):
        name = prefix+str(2*layer)+'.'
        x = x@state[name+'weight'].T+state[name+'bias']
        if layer+1<layers:
            x *= expit(x)
    return x


def direct(donors,address,query,group,state):
    """Sum per-line sufficient statistics by group. No padding or matrix inverses."""
    first = np.flatnonzero(np.r_[True,np.diff(address)!=0])
    prior = np.arange(len(address))-1
    prior[first] = np.r_[first[1:],len(address)]-1
    size = int(max(address.max(),group.max())+1)
    available = address[first]
    out = {k:np.zeros((len(query),27)) for k in CONDITIONS}
    for flipped in (False,True):
        def encode(x):
            if flipped:
                x = x[:,[3,4,5,0,1,2]]
            a = np.repeat(x[:,:3],3,axis=1)
            b = np.tile(x[:,3:],(1,3))
            expected = np.minimum(a,100.)*np.minimum(b,100.)*.01
            minimum = np.minimum(a,b)
            expected[minimum<0.] = minimum[minimum<0.]
            h = mlp(np.arcsinh((100.-x)*.04),state,'',3).reshape(-1,9,6)
            return expected,h[:,:,0],.2+1.8*expit(h[:,:,1]),np.tanh(h[:,:,2:])
        baseline,mu,weight,d = encode(donors[:,:6])
        ref,mean,_,q = encode(query)
        obs = donors[:,6:]
        if flipped:
            obs = obs.reshape(-1,3,3).transpose(0,2,1).reshape(-1,9)
        for k in CONDITIONS:
            position = np.full(9,.0625 if k!='center' else 0.)
            position[4] = .5
            w = np.broadcast_to(position,weight.shape) if k=='isotropic' else weight*position
            rhs = np.zeros((size,4))
            gram = np.tile(np.eye(4),(size,1,1))
            if k!='nopair':
                target = obs[prior] if k=='displaced' else obs
                change = ((target-baseline)*.05-mu).clip(-3.,3.)
                line = d.swapaxes(1,2)*w[:,None]
                gram[available] += np.add.reduceat(line@d,first,axis=0)
                rhs[available] = np.add.reduceat((line@change[:,:,None])[:,:,0],first,axis=0)
            lower = np.linalg.cholesky(gram)
            direction = np.linalg.solve(lower,rhs[:,:,None])
            basis = np.linalg.solve(lower[group],q.transpose(0,2,1))
            delta = (basis*direction[group]).sum(1)
            values = np.column_stack([ref+20.*mean,ref+20.*(mean+delta),(basis**2).sum(1)])
            if flipped:
                values = values.reshape(-1,3,3,3).swapaxes(2,3).reshape(-1,27)
            out[k] += values*.5
    return out


def support(site,phase,files):
    frame = pd.read_pickle(v.original('nci_unmeasured_issued',site+'_masked.pkl')).set_index('center',drop=False)
    assert frame.loc[frame.newplate,'response'].isna().all()
    with np.load(v.original('nci_unmeasured_issued',phase+'/'+site+'_inputs.npz')) as z:
        a,b = frame.loc[z['training_ids']],frame.loc[z['ids']]
        np.testing.assert_array_equal(a.response,z['y'])
    assert not a.newplate.any() and (b.newplate==(phase=='held')).all()
    for cols in [['line','pair'],['experiment','plate']]:
        assert set(map(tuple,a[cols].values)).isdisjoint(map(tuple,b[cols].values))
    wells = ['r0','r1','r2','r3','center','r4','r5','r6','r7']
    assert set(a[wells].values.ravel()).isdisjoint(b[wells].values.ravel())
    with np.load(historical(site,'history')) as f:
        ids = f['ids']
        order = pd.Index(ids[:,1,1]).get_indexer(a.center)
        assert np.all(order>=0) and len(set(order))==len(a)
        np.testing.assert_array_equal(ids[order].reshape(-1,9),a[wells])
        g = f['growth'][order]
        np.testing.assert_array_equal(g[:,1,1],a.response)
    inputs = align(pd.concat([a,b],ignore_index=True),g)
    counts = np.bincount(inputs[1],minlength=inputs[-1].max()+1)[inputs[-1]]
    replicas = []
    for seed in (10330,10331):
        with np.load(files[f'{site}_{seed}.npz']) as state:
            replicas.append(direct(*inputs,dict(state)))
    average = {k:.5*(replicas[0][k]+replicas[1][k]) for k in CONDITIONS}
    with np.load(files[site+'_'+phase+'.npz']) as saved:
        np.testing.assert_array_equal(a.center,saved['support'])
        np.testing.assert_array_equal(b.center,saved['ids'])
        np.testing.assert_array_equal(counts,saved['counts'])
        gap = {k:v.near(average[k],saved[k]) for k in average}
    return average,counts,set(a.center),dict(support=len(a),profiles=len(inputs[0]),queries=len(b),errors=gap)


def output(x,p,panels,counts,y,w,files):
    end = len(y)
    estimates = []
    errors = {}
    with np.load(files['readouts.npz']) as state:
        for mode in [name[:-4] for name in NAMES[:-1]]+['full']:
            block = panels[mode] if mode in panels else panels['full']
            new = np.column_stack([block[:,:18]-p[:,[0]],block[:,18:],np.log(1.+counts)])
            if mode=='static':
                new[:] = 0.
            raw = np.column_stack([x,p[:,2:]-p[:,[0]],new])
            low,high = np.percentile(raw[:end],[25.,75.],axis=0)
            design = np.arcsinh((raw-np.median(raw[:end],axis=0))/np.maximum(high-low,1.))
            start = p[:,4:7].mean(1) if mode=='linked' else p[:,0]
            if mode=='ridge':
                a = np.column_stack([np.ones(len(design)),design])
                train = np.vstack([np.sqrt(w)[:,None]*a[:end],.1*np.eye(a.shape[1])[1:]])
                target = np.r_[np.sqrt(w)*.1*(y-start[:end]),np.zeros(a.shape[1]-1)]
                coeff = np.linalg.lstsq(train,target,rcond=None)[0]
                errors['ridge'] = v.near(coeff,state['ridge'])
                pred = a[end:]@coeff
            elif mode=='tree':
                pred = trees(files['tree.npz'],design[end:])
            else:
                pred = np.mean([mlp(design[end:],state,f'{mode}_{seed}_{k}_',4)[:,0]
                                for seed in (10332,10333) for k in range(3)],axis=0)
            estimates.append(start[end:]+10.*pred)
    return np.column_stack(estimates),errors


def registry(labels):
    base,members,old = pre.registry(labels[:-10])
    first = sorted(members[j][0] for j in old[-4])
    members += [(k,) for k in range(799,808)]
    for j in range(798,808):
        members.extend((i,j) for i in first)
        first.append(j)
    members.append((808,))
    names = ['+'.join(labels[i] for i in row) for row in members]
    def include(pool):
        return np.array([j for j,m in enumerate(members) if pool.issuperset(m)])
    seen = set(first)
    singles = np.array([j for j,m in enumerate(members) if len(m)==1 and m[0] in seen])
    matched = {i for j in old[-2] for i in members[j]}|{798}
    recent = set(range(799,808))
    return names,members,[np.arange(len(names)-1),np.arange(len(base)),*old,
            singles,include(recent),include(matched|recent),include(set(range(804,808)))]


def training(files,packets,older):
    rows,votes,n,singles,y = records(packets[5],older)
    split = earlier.linked_folds(rows)
    estimates = [votes]
    counts = {}
    for label,idx in [('linked',8),('original',9)]:
        held = np.zeros(len(rows),int)
        counts[label] = []
        with np.load(packets[idx]['training.npz']) as fit:
            np.testing.assert_array_equal(rows.center,fit['ids'])
            for k in range(4):
                a,b = (np.flatnonzero(split!=k),np.flatnonzero(split==k)) if idx==8 else earlier.indices(rows,k)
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
    with np.load(packets[4]['training.npz']) as z:
        np.testing.assert_array_equal(z['ids'],rows.center)
        v.near(p,z['p'])

    directory = v.OLD/('nci_replicates_historical_'+earlier.FEATURE[:12])/'data'
    ledger = v.checked(directory/'historical.sha256',earlier.FEATURE)
    pins = {row[66:]:row[:64] for row in ledger.read_text().splitlines()}
    mats,panels,donors = [],[],[]
    initial,coverage = {},{}
    for phase in ('development','held'):
        for site in ('FF','FG'):
            panel = site+'_'+phase
            path = '2026-12-17-nci-replicates/'+panel+'_base0.npy'
            mats.append(np.load(v.checked(directory/path,pins[path])))
            values,counts_by_panel,centers,info = support(site,phase,files)
            if phase=='development':
                initial[site] = centers
            else:
                assert initial[site].issubset(centers)
            panels.append(values)
            donors.append(counts_by_panel)
            coverage[panel] = info
            print(panel,info,flush=True)
    np.testing.assert_array_equal(np.concatenate(donors),n)
    x = np.column_stack([np.vstack(mats),p[:,:2],singles[:,::-1]])
    assert x.shape==(len(n),88)
    weight = rows.groupby(['site','pair']).pair.transform('size')*rows.groupby('site').pair.transform('nunique')*2.
    w = 1./weight.to_numpy()
    combined = {k:np.vstack([panel[k] for panel in panels]) for k in CONDITIONS}
    predictions,errors = output(x,p,combined,n,y,w,files)
    return dict(folds=counts,sources=coverage,errors=errors),np.column_stack([predictions,singles[len(y):,1]]),n[len(y):]


def forecast(rows,p,file,delta,n):
    with np.load(file) as predictions:
        estimates = predictions['values']
        np.testing.assert_array_equal(rows.center,predictions['ids'])
        np.testing.assert_array_equal(n,predictions['donors'])
        assert predictions['names'].tolist()==NAMES
        v.near(delta[:,-1],predictions['high'])
        gap = v.near(delta[:,:10],estimates)
    p = np.column_stack([p,estimates])
    line = p[0,:-1]
    contenders = np.argwhere(abs(line[:,None]+line[None,:]-2.*p[0,-1])<2.e-10)
    assert all(abs(p[:,i]+p[:,j]-2.*p[:,-1]).max()>=2.e-10 for i,j in contenders)
    return p,delta[:,-1]>110.,dict(gap=gap,duplicates=False)


def fixed_contrasts(names,labels,winners,coverage):
    # Each inherited generation adds two groups before the earlier winners.
    fixed = dict(previous_winner=winners[1],expanded_winner=winners[0])
    studies = [1019,1012,1008,1003,998,992,988,984,979,'974L',974,968,956,951,946]
    for j,study in enumerate(studies):
        key = ('winner' if j<7 else 'previous')+str(study)
        fixed[key] = winners[3+2*j]
    choices = dict(challenger='direct891+grid974',endpoint='linear979+uncorrected979',
                   leaderFF='old231.dose_ordered+geometry951',leaderFG='pair891+pool933',
                   anchor='no_noise897+raw906',coverage=coverage)
    fixed.update({alias:names.index(k) for alias,k in choices.items()})
    individual = ['nci','recovery','susceptibility897','raw906','heterogeneity906','factors921',
                  'contextual933',*labels[309:335],*earlier.GRID,*labels[663:-1]]
    fixed.update({k:names.index(k) for k in individual})
    return fixed


def panel_check(old,saved,report,tags,w,points,best,labels,bank,coverage):
    names,members,groups = bank
    keys = KEYS
    picks = saved['winners']
    assert len(names)==len(points) and saved['names'].tolist()==names
    point_gap = v.near(points,saved['mae'])
    prior_gap = v.near(old['mae'],points[:len(old['mae'])])
    assert old['names'].tolist()==names[:len(old['mae'])]
    assert tags==saved['omissions'].tolist() and len(w)==len(picks)
    choices = fixed_contrasts(names,labels,picks[0],coverage)
    fixed = list(choices.values())
    all_keys = keys+list(choices)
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
                  draws=len(w)-nd,fixed_draws=len(long),omissions=nd-1,secondary=additional,
                  posthoc=pre.pre.leader_change(gains[:,[keys.index('previous'),keys.index('expanded_winner')]],nd))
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
    points,best = parent.recover(frame.pair,y,p,w,members,groups,legacy,current,798)
    checked = recheck(frame,y,p,labels,current,legacy,scores['panels'][key],w,points,best,
                      bank,tags,third,coverage,shared)
    weights = w[0]
    prior_winner = members[current['winners'][0,1]]
    start = p[:,labels.index('copula998')]
    losses = dict(nominee=abs(y-p[:,-1]),prior=abs(y-p[:,prior_winner].mean(1)),
                  copula=abs(y-start),static=abs(y-p[:,labels.index('static1033')]),
                  movement=abs(p[:,-1]-start))
    parts = {}
    for label,mask in [('ordinary',~chosen),('high',chosen),('all',np.ones(len(y),bool))]:
        mass = weights*mask
        parts[label] = dict(wells=int(mask.sum()),mass=float(mass.sum()),
                     **{k:float(mass@x) for k,x in losses.items()})
    for k,index in [('nominee',-1),('prior',current['winners'][0,1]),('copula',names.index('copula998')),
                    ('static',names.index('static1033'))]:
        v.near(parts['high'][k]+parts['ordinary'][k],points[index])
    for k in losses:
        v.near(parts['high'][k]+parts['ordinary'][k],parts['all'][k])
    if key.endswith('_date'):
        # Descriptive only. Every lab can pick its own real-valued intercept
        # and signed coefficients in this mathematical lower bound.
        bound = diagnostic.check(y,start,p[:,-10:],frame.pair)
        bound['prior_upper'] = diagnostic.upper(y,p[:,prior_winner],frame.pair)
        v.near(bound['prior_upper'],parts['all']['prior'])
        bound['movement'] = dict(zip(NAMES,weights@abs(p[:,-10:]-start[:,None]),strict=True))
        bound['unavoidable_gap'] = bound['mae_lower']-bound['prior_upper']
        checked['posthoc_bound'] = bound
        print('Post hoc bound',key,bound,flush=True)
    print('Replayed',key,checked['contrast_gap'],flush=True)
    return dict(**checked,parts=parts)


def main(issue_pin,score_pin):
    assert __debug__
    root = pre.OUT
    v.checked(root/'SHA256SUMS','cfc3846d989eb405f026de48a8a8d4356f6a4204093a79b232eab49d10be0539')
    review = json.loads(v.checked(root/'verification.json',
          'b16d80a63877f1b8983f2bff7cafee3575ee7ccf347519eb71ce9927571105b7').read_text())
    assert review['scores']==PRIOR and review['issued']==ISSUED
    v.checked(Path(pre.__file__),review['reviewer'])
    v.checked(Path(diagnostic.__file__),review['diagnostic'])
    previous = json.loads(v.checked(root/'scores/summary.json',PRIOR).read_text())
    scores = json.loads(v.checked(OUT/'scores/summary.json',score_pin).read_text())
    issuer = json.loads(v.checked(OUT/'issued/issued.json',issue_pin).read_text())
    assert scores['study']==issuer['study']==1033 and scores['issued']==issue_pin
    assert issuer['roster']==v.PINS['nci_unmeasured_issued']
    assert issuer['duplicate']=={'FF':False,'FG':False}
    assert scores['previous']==PRIOR and issuer['parent']==ISSUED
    assert scores['outcomes']==v.PINS['nci_unmeasured_scored']
    assert issuer['history']==earlier.audit.audit.ARCHIVE and issuer['plan']==scores['plan']
    v.checked(Path('scripts/systems_growth_conditional.py'),issuer['code'])
    v.checked(Path('scripts/systems_growth_conditional_score.py'),scores['code'])
    v.checked(Path('docs/systems_growth_conditional_plan.md'),issuer['plan'])
    scores_by_site = []
    for site in ('FF','FG'):
        file = site+'_date.npz'
        with np.load(v.checked(OUT/'scores'/file,scores['files'][file])) as z:
            scores_by_site.append(z['mae'])
    shared = v.common_points(*scores_by_site,*(min(x[:112897]) for x in scores_by_site))
    print('Joint point improvements',len(shared),flush=True)
    record = dict(study=1033,issued=issue_pin,scores=score_pin,panels={},forecasts={},
                  reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  diagnostic=hashlib.sha256(Path(diagnostic.__file__).read_bytes()).hexdigest())
    outputs = {k:v.checked(OUT/'issued'/k,h) for k,h in issuer['files'].items()}
    packets = []
    pin = ISSUED
    chain = []
    verifier = pre
    for _ in range(8):
        chain.append(verifier.OUT/'issued')
        verifier = verifier.pre
    for folder in [*chain,verifier.OUT/'issued',parent.OUT/'issued',earlier.OUT/'linked/issued',earlier.OUT/'issued',earlier.audit.OUT/'issued']:
        issued = json.loads(v.checked(folder/'issued.json',pin).read_text())
        packets.append({k:v.checked(folder/k,h) for k,h in issued['files'].items()})
        pin = issued['parent']
    assert pin==earlier.audit.PARENT
    older = earlier.audit.chain(pin)
    summary,delta,counts = training(outputs,packets[2:],older)
    record['training'] = summary
    for site in ('FG','FF'):
        file = site+'.npz'
        rows = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        labels,p = earlier.audit.estimates(site,rows,older,packets[12])
        for files in reversed(packets[:12]):
            with np.load(files[file]) as z:
                np.testing.assert_array_equal(rows.center,z['ids'])
                p = np.column_stack([p,z['values']])
                labels.extend(z['names'].tolist())
        segment = slice(0,11187) if site=='FF' else slice(11187,None)
        n = counts[segment]
        p,chosen,check = forecast(rows,p,outputs[file],delta[segment],n)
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
    terms = ['matched','new_matched',*NAMES[:5]]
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
