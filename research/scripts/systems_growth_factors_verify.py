"""921. Independent, outcome-blind factor and donor replay, then full crossed comparisons."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from scripts import systems_growth_heterogeneity_verify as prior
from scripts.systems_growth_heterogeneity_verify import previous_audit, surface, context, v

OUT = v.ROOT/'analyses/2026-12-19-systems-growth-factors'
PARENT = '81566832bfda71125bcea302ecf4e1c6353a5bf3db369dbf5f00fadb754d2f10'
SCORE = '3ed00b2f47204d90325a4c7b39a455c5a19fc60479b02b181a3ab38ddd5f6b8f'
KEYS = ['all','previous','all291','singles','controls','pre_distribution']


def groups(members):
    def previous(last):
        return np.array([i for i,m in enumerate(members) if max(m)<last or m==(last,)])
    return [np.arange(len(members)-1),previous(290),np.array([i for i,m in enumerate(members) if max(m)<291]),
            np.arange(299),np.array([i for i,m in enumerate(members) if min(m)>=291 and max(m)<299]),previous(281)]


def estimate(donor,bias,scale,load,lines,offset,mode):
    """Literal augmented least squares with no rows for missing donors."""
    take = np.isfinite(donor)
    assert not take[lines].any() and take.sum()>=3
    x = np.column_stack([np.full(len(scale),12.),load*scale[:,None]])
    design = x[take]/scale[take,None]
    response = (donor[take]-bias[take])/scale[take]
    regularizer = np.diag([1.]+[2.]*8)
    wt = np.ones(len(response))
    for step in range(4):
        a = np.vstack([np.sqrt(wt)[:,None]*design,regularizer])
        theta = np.linalg.lstsq(a,np.r_[np.sqrt(wt)*response,np.zeros(9)],rcond=None)[0]
        error = response-design@theta
        if mode!='quadratic' and step!=3:
            wt = (1+(error/1.5)**2)**(-.5)
    applied = x[lines].copy()
    if mode=='displaced':
        applied[:,1:] = scale[lines,None]*load[lines-1]
    sigma = np.sqrt(np.einsum('ij,ji->i',applied,np.linalg.solve(a.T@a,applied.T)))
    rr = np.full(len(lines),12*theta[0])
    diff = applied[:,1:]@theta[1:]
    diagnostics = np.tile([np.sqrt(np.mean((scale[take]*error)**2)),1/np.sum((wt/wt.sum())**2),
                           len(response)],(len(lines),1))
    return np.column_stack([offset,bias[lines],scale[lines],rr,diff,offset+bias[lines]+rr+diff,
                            sigma,diagnostics])


def factors(mat,mode):
    """Recover the factors by assembling each normal matrix from outer products."""
    y = mat-np.nanmedian(mat,axis=1,keepdims=True)
    loc,scale = np.zeros(mat.shape[1]),np.full(mat.shape[1],4.)
    for j,col in enumerate(y.T):
        values = col[np.isfinite(col)]
        if len(values):
            loc[j] = np.median(values)
            scale[j] = max(4.,1.4826*np.median(abs(values-loc[j])))
    if mode=='constant':
        scale[:] = np.median(scale)
    valid = np.isfinite(y)
    z = np.nan_to_num((y-loc)/scale)
    # SVD and the eigensystem agree up to signs and rotations of tied axes.
    u = np.linalg.svd(z.clip(-3,3),full_matrices=False)[2][:8].T*np.sqrt(len(loc)/8)
    def update(x,target,mask,errors,penalty):
        w = mask.astype(float)
        if mode!='quadratic':
            w /= np.sqrt(1+(errors/1.5)**2)
        outer = (x[:,:,None]*x[:,None,:]).reshape(len(x),64)
        gram = (w@outer).reshape(len(w),8,8)+penalty*np.eye(8)
        return np.linalg.solve(gram,((w*target)@x)[:,:,None])[:,:,0]
    error = z
    for _ in range(6):
        b = update(u,z,valid,error,4.)
        u = update(b,z.T,valid.T,z.T-u@b.T,16.)
        error = z-b@u.T
    return loc,scale,u


def nested(train,test,z,base):
    """Rebuild all six omitted-fold median models from the masked support."""
    n = len(train)
    fold = prior.folds(train,test)
    np.testing.assert_array_equal(z['fold'],fold)
    np.testing.assert_array_equal(base['fold'],fold)
    np.testing.assert_array_equal(base['start'],z['start'])
    split = fold[:n]
    fits = z['fits']
    np.testing.assert_array_equal(fits[split,np.arange(n)],base['fits'][:n,1])
    a,b = [train[[k+'0',k+'1',k+'2','dose_'+k]].to_numpy(dtype=float) for k in 'ab']
    mean = (a+b)*.5
    diff = .5*(a-b)*np.sign(a[:,1:2]-b[:,1:2])
    low = np.minimum(a[:,1],b[:,1])
    independent = np.where(low<0,low,a[:,1].clip(max=100)*b[:,1].clip(max=100)/100)
    inputs = np.column_stack([mean+diff,mean-diff,np.abs(b-a),low,independent])
    outcome = train.response.to_numpy()
    worst = 0.
    for i in range(4):
        for j in range(i+1,4):
            keep = (split!=i)&(split!=j)
            reg = HistGradientBoostingRegressor(loss='quantile',quantile=.5,max_iter=65,
                    max_leaf_nodes=11,learning_rate=.085,min_samples_leaf=100,l2_regularization=2.,
                    early_stopping=False,random_state=906)
            reg.fit(inputs[keep],outcome[keep])
            for k,h in [(i,j),(j,i)]:
                worst = max(worst,v.near(reg.predict(inputs[split==h]),fits[k,split==h]))
    return worst


def check_block(train,test,z,base):
    gap = nested(train,test,z,base)
    both = pd.concat([train,test],ignore_index=True)
    a,b = both.dose_a.to_numpy(),both.dose_b.to_numpy()
    flip = both['first'].astype(str)>both.second.astype(str)
    frame = pd.DataFrame(dict(pair=both.pair,line=both.line,a=np.where(flip,b,a),b=np.where(flip,a,b)))
    names = ['pair','a','b']
    lines = sorted(set(both.line))
    code = {value:i for i,value in enumerate(lines)}
    q = frame.iloc[len(train):].groupby(names).indices
    line = np.array([code[v] for v in test.line])
    features = np.zeros_like(z['features'])
    params = z['params']
    curve = base['fits'][len(train):,1]-z['start']
    parameter_gap = 0.
    for k in range(4):
        rows = frame.iloc[:len(train)].copy()
        rows['error'] = train.response.to_numpy()-z['fits'][k]
        values = rows.groupby(names+['line']).error.median().unstack().reindex(columns=lines)
        values = values[values.count(axis=1)>=3]
        selected = set(train.pair[z['fold'][:len(train)]==k])
        mask = values.index.get_level_values(0).isin(selected)
        histories = values[~mask].to_numpy()
        focal = values[mask]
        for j,mode in enumerate(('full','quadratic','constant')):
            bias,scale,load = factors(histories,mode)
            expected = params[k,j,:,2:]
            parameter_gap = max(parameter_gap,v.near(params[k,j,:,:2],np.column_stack([bias,scale])),
                                v.near(load@load.T,expected@expected.T))
            options = [(4,'full',load),(0,'intercept',0.*load),(3,'displaced',load)] if j==0 else [(j,mode,load)]
            for key,donor in zip(focal.index,focal.to_numpy(),strict=True):
                if key not in q:
                    continue
                ids = q[key]
                for ix,label,factor in options:
                    features[ix,ids] = estimate(donor,bias,scale,factor,line[ids],curve[ids],label)
    return dict(nested_gap=gap,loadings_gap=parameter_gap,feature_gap=v.near(features,z['features']),
                supported=int((features[-1,:,-1]>0).sum()),n=len(test))


def support(site,files,pred,labels,parent):
    frame = pd.read_pickle(v.original('nci_unmeasured_issued',site+'_masked.pkl'))
    assert frame.loc[frame.newplate,'response'].isna().all()
    counts = {}
    for phase in ('development','held'):
        source = frame.loc[~frame.newplate]
        if phase=='development':
            labels_plate = source.experiment+'/'+source.plate
            target = labels_plate.map({label:int.from_bytes(hashlib.sha256(
                ('nci-archive-design-'+label).encode()).digest()[:8],'big')%6==0 for label in labels_plate.unique()})
            history = source[~target]
            excluded = set(zip(history.line,history.pair))
            query = source[target & ~np.array([k in excluded for k in zip(source.line,source.pair)])]
        else:
            history,query = source,frame[frame.newplate]
        for keys in [('experiment','plate'),('line','pair')]:
            assert set(history[list(keys)].itertuples(index=False,name=None)).isdisjoint(
                query[list(keys)].itertuples(index=False,name=None))
        wells = ['center']+['r'+str(i) for i in range(8)]
        assert set(history[wells].to_numpy().ravel()).isdisjoint(query[wells].to_numpy().ravel())
        key = site+'_'+phase+'.npz'
        with np.load(files[key]) as z, np.load(v.checked(prior.OUT/'issued'/key,parent['files'][key])) as earlier:
            np.testing.assert_array_equal(z['support'],history.center)
            np.testing.assert_array_equal(z['ids'],query.center)
            counts[phase] = check_block(history,query,dict(z),dict(earlier))
            if phase=='held':
                with np.load(files[site+'.npz']) as a:
                    activation = a['activation']
                anchor = pred[:,[labels.index('no_noise897'),labels.index('raw906')]].mean(1)
                corrected = anchor[:,None]+.5*(activation[:,0]-activation[:,1]).T
                v.near(corrected,pred[:,[293,294,295,296,299]])
                np.testing.assert_equal(activation[-1].T,pred[:,291:293])
                unsupported = z['features'][-1,:,-1]==0
                np.testing.assert_equal(anchor[unsupported],pred[unsupported,-1])
        print('Rebuilt folds and transfers',site,phase,flush=True)
    return counts

def replay(key,r,y,p,labels,scores,previous,shared):
    report = scores['panels'][key]
    with np.load(v.checked(OUT/'scores'/(key+'.npz'),scores['files'][key+'.npz'])) as f:
        saved = dict(f)
    names,members = v.field(labels)
    roster = groups(members)
    assert len(names)==44851 and names==saved['names'].tolist()
    third = 'experiment' if key.endswith('experiment') else 'date'
    tags,deleted = v.deletions(r,third)
    nd = len(tags)
    assert tags==saved['omissions'].tolist()
    w = np.empty((nd+2048,len(y)))
    w[:nd] = deleted
    del deleted
    count = nd
    for b in v.sampling(r,third,2048):
        w[count:count+len(b)] = b
        count += len(b)
    w = w[:count]
    points,best = context.prior.reselect(r.pair,y,p,w,members,roster,saved['winners'])
    point_gap = v.near(points,saved['mae'])
    old_file = prior.OUT/'scores'/(key+'.npz')
    with np.load(v.checked(old_file,previous['files'][key+'.npz'])) as f:
        old_points = pd.Series(points,index=names).iloc[roster[1]]
        assert len(f['mae'])==len(old_points)==42196
        prior_gap = v.near(f['mae'],old_points.loc[f['names']])
    fixed = saved['winners'][0,[1,0]].tolist()+[names.index(k) for k in
        ('no_noise897+raw906','nci','recovery','susceptibility897','raw906','heterogeneity906')]+list(range(291,299))
    keys = KEYS+['previous_winner','expanded_winner','anchor','nci','recovery','susceptibility897',
                 'raw906','heterogeneity906']+labels[291:299]
    assert keys==list(report['groups'])==saved['groups'].tolist()
    def errors(ids):
        return np.column_stack([abs(y-p[:,members[i]].mean(1)) for i in ids])
    error = errors(fixed+[-1])
    short = w@error
    joint = np.column_stack([best,short[:,:-1]-short[:,[-1]]])
    gap = v.near(joint,saved['gains'])
    extra = {}
    for a in range(0,len(shared),100):
        options = shared[a:a+100]
        vs_prior = best[:,[1]]-w@(errors(options)-error[:,[-1]])
        extra.update({names[i]:dict(mae=points[i],**v.descriptive(vs_prior[:,j],nd))
                      for j,i in enumerate(options)})
    del w
    long = np.vstack([b@error for b in v.sampling(r,third,32768)])
    contrast = long[:,:-1]-long[:,[-1]]
    fixed_gap = v.near(contrast,saved['fixed_draws'])
    assert report['draws']==count-nd and report['fixed_draws']==len(long)
    assert report['wells']==len(r) and report['pairs']==r.pair.nunique()
    assert report['rank']==1+int((saved['mae'][:-1]<saved['mae'][-1]).sum())
    v.near(report['mae'],points[-1])
    for j,(k,i) in enumerate(zip(keys,[*saved['winners'][0],*fixed],strict=True)):
        info = report['groups'][k]
        assert info['winner']==names[i]
        v.near([info['mae'],info['gain'],info['pct'],info['worst_deletion']],
               [points[i],joint[0,j],100*joint[0,j]/points[i],joint[1:nd,j].min()])
        assert info['negative']==int((saved['gains'][1:nd,j]<=0).sum())
        v.limits(info['ci'],joint[nd:,j])
        if j>=len(roster):
            v.limits(info['fixed_ci'],contrast[:,j-len(roster)])
    print('Replayed',key,flush=True)
    return dict(point_gap=point_gap,prior_gap=prior_gap,contrast_gap=gap,fixed_gap=fixed_gap,
                draws=count-nd,fixed_draws=len(long),omissions=nd-1,secondary=extra)


def main(issue_pin,score_pin):
    if not __debug__:
        raise ValueError('Assertions required')
    v.checked(Path(context.prior.__file__),'156f5e0d29f7be660147529719c992364c4375d60abcdefb29749db317233b5b')
    v.checked(Path(v.__file__),'4d83c1a75611bb816071d067abef61a09903a27130f53e6d79c8571690f50e04')
    scores = json.loads(v.checked(OUT/'scores/summary.json',score_pin).read_text())
    issued = json.loads(v.checked(OUT/'issued/issued.json',issue_pin).read_text())
    previous = json.loads(v.checked(prior.OUT/'scores/summary.json',SCORE).read_text())
    parent = json.loads(v.checked(prior.OUT/'issued/issued.json',PARENT).read_text())
    start897 = json.loads(v.checked(previous_audit.OUT/'issued/issued.json',prior.PARENT).read_text())
    latent = json.loads(v.checked(surface.OUT/'issued/issued.json',previous_audit.PARENT).read_text())
    controls = json.loads(v.checked(context.OUT/'issued/issued.json',surface.PARENT).read_text())
    transport = json.loads(v.checked(context.prior.ROOT/'issued/issued.json',context.PARENT).read_text())
    recovery = json.loads(v.checked(v.OUT/'issued/issued.json',context.prior.ISSUED).read_text())
    assert issued['study']==scores['study']==921 and scores['issued']==issue_pin
    assert issued['parent']==PARENT and scores['previous']==SCORE and previous['issued']==PARENT
    assert parent['parent']==prior.PARENT and start897['parent']==previous_audit.PARENT and latent['parent']==surface.PARENT and controls['parent']==context.PARENT and scores['outcomes']==v.PINS['nci_unmeasured_scored']
    v.checked(Path('scripts/systems_growth_factors.py'),issued['code'])
    v.checked(Path('scripts/systems_growth_factors_score.py'),scores['code'])
    v.checked(Path('docs/systems_growth_factors_plan.md'),issued['plan'])
    verified = {k:v.checked(OUT/'issued'/k,h) for k,h in issued['files'].items()}
    point,limit = [],[]
    for s in ('FF','FG'):
        key = s+'_date'
        with np.load(v.checked(OUT/'scores'/(key+'.npz'),scores['files'][key+'.npz'])) as f:
            point.append(f['mae'])
            names = f['names'].tolist()
        limit.append(scores['panels'][key]['groups']['previous']['mae'])
    shared = v.common_points(*point,*limit)
    print('Joint point improvements',len(shared),flush=True)
    results,validation = {},{}
    for site,n in [('FG',3960),('FF',11187)]:
        rows = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        files = [v.original('nci_vote_historical',site+'_issued.npz')]
        for root,ledger in [(v.OUT,recovery),(context.prior.ROOT,transport),(context.OUT,controls),(surface.OUT,latent),(previous_audit.OUT,start897),(prior.OUT,parent)]:
            files.append(v.checked(root/'issued'/(site+'.npz'),ledger['files'][site+'.npz']))
        labels,parts = [],[]
        for file in files+[verified[site+'.npz']]:
            with np.load(file) as z:
                np.testing.assert_array_equal(z['ids'],rows.center)
                parts.append(z['values'])
                labels.extend(z['names'].tolist())
        p = np.column_stack(parts)
        assert p.shape==(n,300) and labels[-1]=='factors921'
        validation[site] = support(site,verified,p,labels,parent)
        single = rows.pair.isin([k for k,g in rows.groupby('pair') if len(set(g.line))==1]).to_numpy()
        with np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],rows.center)
            y = z['values']
        for view in ('date','experiment','single','multiple'):
            key = site+'_'+view
            keep = {'single':single,'multiple':~single}.get(view,np.ones(n,bool))
            results[key] = replay(key,rows[keep],y[keep],p[keep],labels,scores,previous,shared)
    passed = {k:all(g['ci']['0.975'][0]>0 and g['negative']==0
                    for g in (scores['panels'][s+'_date']['groups'][k] for s in ('FG','FF')))
              for k in ('all','anchor','intercept921','displaced921','quadratic921','constant921')}
    passed['attribution'] = all(passed[k] for k in ('anchor','intercept921','displaced921'))
    assert passed==scores['passed']
    record = dict(study=921,issued=issue_pin,scores=score_pin,passed=passed,panels=results,
                  shared=[names[i] for i in shared],support=validation,
                  reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (OUT/'verification.json').open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    main(*sys.argv[1:])
