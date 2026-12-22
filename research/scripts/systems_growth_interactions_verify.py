"""946. Verify all interaction inversions, calibrated shift and full comparison."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from scripts import systems_growth_transfer_verify as previous_check
from scripts.systems_growth_heterogeneity_verify import previous_audit, surface, context, v

parent_audit = previous_check.parent_audit
prior = parent_audit.prior
factors = parent_audit.parent_audit
OUT = v.ROOT/'analyses/2026-12-19-systems-growth-interactions'
PARENT = 'a0d0fdd42d0b3c9ae6943e96460bfdbbac4741be3e2f4fdc4ddc843b1e8469cb'
SCORE = '31d31226ae3ca2b0d248af4d91f928b570544673a6109cf45018998b716627fc'
KEYS = ['all','previous','all318','singles','controls','pre_calendar']


def groups(members):
    def previous(last):
        return np.array([i for i,m in enumerate(members) if max(m)<last or m==(last,)])
    return [np.arange(len(members)-1),previous(317),np.array([i for i,m in enumerate(members) if max(m)<318]),
            np.arange(326),np.array([i for i,m in enumerate(members) if min(m)>=318 and max(m)<326]),previous(308)]


def equations(rows,y,fits,fold,start,features,shifts):
    """Exp odds in place of log sums. Invert independently on an odds scale."""
    n = len(y)
    def odds(g):
        h = np.clip(g,-96.,96.)
        return (100.-h)/(100.+h)
    raw = rows[['a0','a1','a2','b0','b1','b2']].to_numpy().reshape(len(rows),2,3)
    slopes = .5*np.log(odds(raw[:,:,2])/odds(raw[:,:,0]))
    keys = pd.DataFrame(dict(line=rows.line.to_numpy().repeat(2),
           agent=rows[['first','second']].astype(str).to_numpy().ravel(),
           dose=rows[['dose_a','dose_b']].to_numpy().ravel()))
    local = keys.iloc[:2*n].assign(change=slopes[:n].ravel()).groupby(['line','agent','dose']).change.median()
    typical = keys.join(local,on=['line','agent','dose']).change.to_numpy().reshape(len(rows),2)
    pooled = np.where(np.isnan(typical),slopes,(slopes+typical)/2.).clip(.12,2.)
    a,b = raw[:,0,1],raw[:,1,1]
    expected = np.where(np.minimum(a,b)<0,np.minimum(a,b),a.clip(max=100)*b.clip(max=100)/100)
    center = np.where(fold<0,expected,fits[:,1])
    mid = center.clip(-96,96)
    location = odds(mid)
    shares = odds(raw[:,:,1])
    shares /= shares.sum(1,keepdims=True)
    flipped = rows['first'].astype(str).to_numpy()>rows.second.astype(str).to_numpy()
    da,db = rows.dose_a.to_numpy(),rows.dose_b.to_numpy()
    table = pd.DataFrame(dict(pair=rows.pair.to_numpy(),left=np.where(flipped,db,da),
                              right=np.where(flipped,da,db),line=rows.line.to_numpy()))
    key = ['pair','left','right']
    dest = pd.MultiIndex.from_frame(table.iloc[n:][key])
    estimates,slip = [],0.
    for j,rates in enumerate([np.ones_like(slopes),pooled,slopes.clip(.12,2.),pooled[:,::-1],pooled]):
        derivative = -200.*location/(1.+location)**2*(shares*rates).sum(1)
        if j==1:
            t = ((y-mid[:n])/derivative[:n]).clip(-4.,4.)
        else:
            c,d = (shares*location[:,None])[:n].T
            u,v0 = rates[:n].T
            t = np.zeros(n)
            for k in range(1,47):
                growth = 200./(1.+c*np.exp(t*u)+d*np.exp(t*v0))-100.
                t += np.where(growth>y,4./2**k,-4./2**k)
        slip = max(slip,float(np.max(abs(t-shifts[j]))))
        donors = table.iloc[:n].assign(t=t).groupby(key+['line']).t.median().groupby(level=[0,1,2])
        size = donors.size().reindex(dest,fill_value=0).to_numpy()
        shifts0 = donors.quantile([.1,.25,.5,.75,.9]).unstack().reindex(dest).to_numpy()
        shifts0[size<3] = 0.
        def curve(t):
            if j==1:
                return mid[n:]+derivative[n:]*t
            change = (shares[n:]*np.exp(rates[n:]*np.asarray(t).reshape(-1,1))).sum(1)
            return 200./(1.+location[n:]*change)-100.
        values = [curve(t)-start for t in shifts0.T]
        estimates.append(np.column_stack([*values,center[n:]-start,curve(-1.)-mid[n:],curve(1.)-mid[n:],
            np.log(size+1.),shifts0[:,2],shifts0[:,3]-shifts0[:,1]]))
    discrepancy = float(np.max(abs(np.stack(estimates)-features)))
    assert slip<1.e-9 and discrepancy<2.e-8
    return dict(feature_gap=discrepancy,shift_gap=slip,support=n,queries=len(start),
                unknown=int(np.sum(fold<0)),sparse=int(np.sum(size<3)),median_lines=float(np.median(size)),
                slopes_at_floor=float(np.mean(pooled[n:]<=.12)),
                shift_at_edge=float(np.mean(abs(shifts[-1])>=4.-1.e-9)),
                median_relocation=float(np.median(abs(features[-1,:,2]-features[0,:,2]))))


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
                                      z['start'],z['features'],z['shifts'])
            print('Checked five interaction inversions',site,phase,flush=True)
    with np.load(files[site+'.npz']) as a:
        act = a['activation']
    assert act.shape==(5,2,len(pred))
    anchor = pred[:,[labels.index('no_noise897'),labels.index('raw906')]].mean(1)
    corrected = anchor[:,None]+(act[:,0]-act[:,1]).T/2.
    v.near(corrected,pred[:,[320,321,322,323,326]])
    v.near(act[-1].T,pred[:,318:320])
    counts['held']['median_correction'] = float(np.median(abs(pred[:,-1]-anchor)))
    return counts


def replay(key,r,y,p,labels,scores,previous,shared):
    report = scores['panels'][key]
    with np.load(v.checked(OUT/'scores'/(key+'.npz'),scores['files'][key+'.npz'])) as f:
        saved = dict(f)
    names,members = v.field(labels)
    roster = groups(members)
    assert len(names)==53302 and names==saved['names'].tolist()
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
    old_file = previous_check.OUT/'scores'/(key+'.npz')
    with np.load(v.checked(old_file,previous['files'][key+'.npz'])) as f:
        old_points = pd.Series(points,index=names).iloc[roster[1]]
        assert len(f['mae'])==len(old_points)==50404
        prior_gap = v.near(f['mae'],old_points.loc[f['names']])
    fixed = saved['winners'][0,[1,0]].tolist()+[names.index(k) for k in
        ('no_noise897+raw906','nci','recovery','susceptibility897','raw906','heterogeneity906','factors921','contextual933')]+list(range(309,326))
    keys = KEYS+['previous_winner','expanded_winner','anchor','nci','recovery','susceptibility897',
                 'raw906','heterogeneity906','factors921','contextual933']+labels[309:326]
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
    previous = json.loads(v.checked(previous_check.OUT/'scores/summary.json',SCORE).read_text())
    calendar = json.loads(v.checked(previous_check.OUT/'issued/issued.json',PARENT).read_text())
    assert calendar['parent']==previous_check.PARENT
    parent = json.loads(v.checked(parent_audit.OUT/'issued/issued.json',calendar['parent']).read_text())
    factor = json.loads(v.checked(factors.OUT/'issued/issued.json',parent_audit.PARENT).read_text())
    hist = json.loads(v.checked(prior.OUT/'issued/issued.json',factors.PARENT).read_text())
    start897 = json.loads(v.checked(previous_audit.OUT/'issued/issued.json',prior.PARENT).read_text())
    latent = json.loads(v.checked(surface.OUT/'issued/issued.json',previous_audit.PARENT).read_text())
    controls = json.loads(v.checked(context.OUT/'issued/issued.json',surface.PARENT).read_text())
    transport = json.loads(v.checked(context.prior.ROOT/'issued/issued.json',context.PARENT).read_text())
    recovery = json.loads(v.checked(v.OUT/'issued/issued.json',context.prior.ISSUED).read_text())
    assert issued['study']==scores['study']==946 and scores['issued']==issue_pin
    assert issued['parent']==PARENT and scores['previous']==SCORE and previous['issued']==PARENT
    assert parent['parent']==parent_audit.PARENT and factor['parent']==factors.PARENT
    assert hist['parent']==prior.PARENT and start897['parent']==previous_audit.PARENT and latent['parent']==surface.PARENT and controls['parent']==context.PARENT and scores['outcomes']==v.PINS['nci_unmeasured_scored']
    v.checked(Path('scripts/systems_growth_interactions.py'),issued['code'])
    v.checked(Path('scripts/systems_growth_interactions_score.py'),scores['code'])
    v.checked(Path('docs/systems_growth_interactions_plan.md'),issued['plan'])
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
        for root,ledger in [(v.OUT,recovery),(context.prior.ROOT,transport),(context.OUT,controls),(surface.OUT,latent),(previous_audit.OUT,start897),(prior.OUT,hist),(factors.OUT,factor),(parent_audit.OUT,parent),(previous_check.OUT,calendar)]:
            files.append(v.checked(root/'issued'/(site+'.npz'),ledger['files'][site+'.npz']))
        labels,parts = [],[]
        for file in files+[verified[site+'.npz']]:
            with np.load(file) as z:
                np.testing.assert_array_equal(z['ids'],rows.center)
                parts.append(z['values'])
                labels.extend(z['names'].tolist())
        p = np.column_stack(parts)
        assert p.shape==(n,327) and labels[-1]=='interactions946'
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
              for k in ('all','anchor','unit946','tangent946','swapped946','unshrunk946')}
    passed['attribution'] = all(passed[k] for k in ('anchor','unit946','tangent946','swapped946'))
    assert passed==scores['passed']
    record = dict(study=946,issued=issue_pin,scores=score_pin,passed=passed,panels=results,
                  shared=[names[i] for i in shared],support=validation,
                  reviewer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (OUT/'verification.json').open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    main(*sys.argv[1:])
