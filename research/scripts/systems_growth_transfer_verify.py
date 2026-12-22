"""940. Verify each weighted equilibrium, calibrated shift and full comparison."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from scripts import systems_growth_contextual_verify as parent_audit
from scripts.systems_growth_heterogeneity_verify import previous_audit, surface, context, v

prior = parent_audit.prior
factors = parent_audit.parent_audit
OUT = v.ROOT/'analyses/2026-12-19-systems-growth-transfer'
PARENT = 'ec273212653718e0edaa4faa0d18a44e288635609813ef3a1533393215ef3ac6'
SCORE = '52cb8273d74e26c8d3f2bf1c6337f0b16c32eec224531a77bd0294bde3470b23'
KEYS = ['all','previous','all309','singles','controls','pre_attention']


def groups(members):
    def previous(last):
        return np.array([i for i,m in enumerate(members) if max(m)<last or m==(last,)])
    return [np.arange(len(members)-1),previous(308),np.array([i for i,m in enumerate(members) if max(m)<309]),
            np.arange(317),np.array([i for i,m in enumerate(members) if min(m)>=309 and max(m)<317]),previous(299)]


def equations(rows,y,fits,fold,start,features,params):
    """Build sorted keys from strings. Check normal equations by summing innovations."""
    a,b = rows.a1.to_numpy(),rows.b1.to_numpy()
    expected = np.where(np.minimum(a,b)<0,np.minimum(a,b),a.clip(max=100)*b.clip(max=100)/100)
    center = np.where(fold<0,expected,fits[:,1])
    width = np.clip(np.diff(fits[:,[0,2]],axis=1).ravel()/1.6832,6.,40.)
    width[fold<0] = 20.
    dates = pd.to_datetime(rows.date,format='%m/%d/%Y').to_numpy(dtype='datetime64[D]').astype(int)
    reverse = rows['first'].astype(str).to_numpy()>rows.second.astype(str).to_numpy()
    da,db = rows.dose_a.to_numpy(),rows.dose_b.to_numpy()
    line = rows.line.to_numpy()
    agents = rows[['first','second']].astype(str).to_numpy().ravel()
    levels = np.column_stack([da,db]).ravel()
    dose = [agents,levels]
    repeated = [np.repeat(line,2),*dose]
    pair = [rows.pair.to_numpy(),np.where(reverse,db,da),np.where(reverse,da,db)]
    block_keys = [[line],pair,repeated,[line],[line],dose,repeated]
    n = len(y)
    m = len(rows)
    dim = 0
    mapping,penalties,changes,permutation = [],[],[],[]
    for h,(keys,alpha) in enumerate(zip(block_keys,[20,4,6,12,24,16,8],strict=True)):
        calendar = dates.repeat(len(keys[0])//m) if h>=3 else np.zeros(len(keys[0]),int)
        unique = pd.DataFrame(dict(enumerate(keys))).assign(date=calendar)
        group = unique.groupby(list(unique),sort=True).ngroup().to_numpy()
        levels0 = unique.drop_duplicates().sort_values(list(unique))
        boundaries = ~levels0.duplicated(list(range(len(keys)))).to_numpy()
        current = levels0.date.to_numpy()
        lag = current-np.roll(current,1)
        lag[boundaries] = 0
        nxt = np.arange(len(current))+dim+1
        nxt[np.r_[boundaries[1:],True]] = np.where(boundaries)[0]+dim
        mapping.append(group.reshape(m,-1)+dim)
        penalties.extend([alpha]*len(current))
        changes.extend(lag)
        permutation.extend(nxt)
        dim += len(current)
    penalty = np.asarray(penalties)
    gap = np.asarray(changes)
    col = np.column_stack(mapping)
    assert params.shape==(4,4,len(penalty))
    interaction = np.clip(np.column_stack([b,a])/100.,.15,1.)
    factor = np.clip((center-65.)/40.,-2.,1.5)
    unit = np.ones(len(rows))
    codes = col[:n].ravel()
    observations = y-center[:n]
    terms = []
    check = 0.
    for version,steps in enumerate(params):
        values = np.column_stack([unit,unit,interaction,unit,factor,interaction,interaction])
        if version==0:
            values[:,4:] = 0.
        if version==2:
            values[:,5] = 0.
        regular = np.where(gap>0)[0] if version!=1 else np.array([],int)
        rho = np.exp(-gap[regular]/45.)
        error = np.zeros(n)
        def aggregate(weights):
            return np.bincount(codes,(weights[:,None]*values[:n]).ravel(),minlength=dim)
        for beta in steps:
            mass = 100./width[:n]**2/np.sqrt(1.+(error/(1.5*width[:n]))**2)
            predicted = np.einsum('ij,ij->i',values[:n],beta[col[:n]])
            error = observations-predicted
            innovation = (beta[regular]-rho*beta[regular-1])/(1.-rho**2)
            derivative = penalty*beta
            derivative[regular] = penalty[regular]*innovation
            derivative[regular-1] -= rho*penalty[regular]*innovation
            discrepancy = np.linalg.norm(aggregate(mass*error)-derivative)
            check = max(check,discrepancy/max(.01,np.linalg.norm(aggregate(mass*observations))))
            assert check<2.e-9
        for coef in ([beta[permutation],beta] if version==3 else [beta]):
            c = values[n:]*coef[col[n:]]
            blocks = np.column_stack([c[:,0],c[:,1],c[:,2]+c[:,3],c[:,4],c[:,5],
                                      c[:,6]+c[:,7],c[:,8]+c[:,9]])
            delta = c.sum(1)
            location = center[n:]-start
            terms.append(np.column_stack([blocks,delta,location,width[n:],delta+location]))
    change = np.median(abs(terms[-1][:,7]-terms[1][:,7]))
    return dict(relative_residual=float(check),feature_gap=v.near(np.stack(terms),features),
                coefficients=len(penalty),support=n,queries=m-n,unknown=int(np.sum(fold<0)),
                dynamic_keys=int((gap>0).sum()),median_gap=float(np.median(gap[gap>0])),
                median_absolute_smoothing=float(change))


def support(site,files,pred,labels,hist):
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
        with np.load(files[key]) as z, np.load(v.checked(prior.OUT/'issued'/key,hist['files'][key])) as earlier:
            np.testing.assert_array_equal(z['support'],history.center)
            np.testing.assert_array_equal(z['ids'],query.center)
            np.testing.assert_array_equal(earlier['fold'],prior.folds(history,query))

            np.testing.assert_array_equal(earlier['start'],z['start'])
            np.testing.assert_array_equal(earlier['fold'],z['fold'])
            counts[phase] = equations(pd.concat([history,query],ignore_index=True),
                                      history.response.to_numpy(),earlier['fits'],z['fold'],
                                      z['start'],z['features'],z['params'])
            print('Checked 16 normal equations',site,phase,flush=True)
    with np.load(files[site+'.npz']) as a:
        act = a['activation']
    assert act.shape==(5,2,len(pred))
    anchor = pred[:,[labels.index('no_noise897'),labels.index('raw906')]].mean(1)
    corrected = anchor[:,None]+(act[:,0]-act[:,1]).T/2.
    v.near(corrected,pred[:,[311,312,313,314,317]])
    v.near(act[-1].T,pred[:,309:311])
    counts['held']['median_correction'] = float(np.median(abs(pred[:,-1]-anchor)))
    return counts


def replay(key,r,y,p,labels,scores,previous,shared):
    report = scores['panels'][key]
    with np.load(v.checked(OUT/'scores'/(key+'.npz'),scores['files'][key+'.npz'])) as f:
        saved = dict(f)
    names,members = v.field(labels)
    roster = groups(members)
    assert len(names)==50404 and names==saved['names'].tolist()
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
    old_file = parent_audit.OUT/'scores'/(key+'.npz')
    with np.load(v.checked(old_file,previous['files'][key+'.npz'])) as f:
        old_points = pd.Series(points,index=names).iloc[roster[1]]
        assert len(f['mae'])==len(old_points)==47587
        prior_gap = v.near(f['mae'],old_points.loc[f['names']])
    fixed = saved['winners'][0,[1,0]].tolist()+[names.index(k) for k in
        ('no_noise897+raw906','nci','recovery','susceptibility897','raw906','heterogeneity906','factors921','contextual933')]+list(range(309,317))
    keys = KEYS+['previous_winner','expanded_winner','anchor','nci','recovery','susceptibility897',
                 'raw906','heterogeneity906','factors921','contextual933']+labels[309:317]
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
    previous = json.loads(v.checked(parent_audit.OUT/'scores/summary.json',SCORE).read_text())
    parent = json.loads(v.checked(parent_audit.OUT/'issued/issued.json',PARENT).read_text())
    factor = json.loads(v.checked(factors.OUT/'issued/issued.json',parent_audit.PARENT).read_text())
    hist = json.loads(v.checked(prior.OUT/'issued/issued.json',factors.PARENT).read_text())
    start897 = json.loads(v.checked(previous_audit.OUT/'issued/issued.json',prior.PARENT).read_text())
    latent = json.loads(v.checked(surface.OUT/'issued/issued.json',previous_audit.PARENT).read_text())
    controls = json.loads(v.checked(context.OUT/'issued/issued.json',surface.PARENT).read_text())
    transport = json.loads(v.checked(context.prior.ROOT/'issued/issued.json',context.PARENT).read_text())
    recovery = json.loads(v.checked(v.OUT/'issued/issued.json',context.prior.ISSUED).read_text())
    assert issued['study']==scores['study']==940 and scores['issued']==issue_pin
    assert issued['parent']==PARENT and scores['previous']==SCORE and previous['issued']==PARENT
    assert parent['parent']==parent_audit.PARENT and factor['parent']==factors.PARENT
    assert hist['parent']==prior.PARENT and start897['parent']==previous_audit.PARENT and latent['parent']==surface.PARENT and controls['parent']==context.PARENT and scores['outcomes']==v.PINS['nci_unmeasured_scored']
    v.checked(Path('scripts/systems_growth_transfer.py'),issued['code'])
    v.checked(Path('scripts/systems_growth_transfer_score.py'),scores['code'])
    v.checked(Path('docs/systems_growth_transfer_plan.md'),issued['plan'])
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
        for root,ledger in [(v.OUT,recovery),(context.prior.ROOT,transport),(context.OUT,controls),(surface.OUT,latent),(previous_audit.OUT,start897),(prior.OUT,hist),(factors.OUT,factor),(parent_audit.OUT,parent)]:
            files.append(v.checked(root/'issued'/(site+'.npz'),ledger['files'][site+'.npz']))
        labels,parts = [],[]
        for file in files+[verified[site+'.npz']]:
            with np.load(file) as z:
                np.testing.assert_array_equal(z['ids'],rows.center)
                parts.append(z['values'])
                labels.extend(z['names'].tolist())
        p = np.column_stack(parts)
        assert p.shape==(n,318) and labels[-1]=='transfer940'
        validation[site] = support(site,verified,p,labels,hist)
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
              for k in ('all','anchor','static940','independent940','shifted940','intercept940')}
    passed['attribution'] = all(passed[k] for k in ('anchor','static940','independent940','shifted940'))
    assert passed==scores['passed']
    record = dict(study=940,issued=issue_pin,scores=score_pin,passed=passed,panels=results,
                  shared=[names[i] for i in shared],support=validation,
                  reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (OUT/'verification.json').open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    main(*sys.argv[1:])
