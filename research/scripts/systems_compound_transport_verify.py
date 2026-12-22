"""1002 independent replay. Reconstruct the visible profiles, scores and paired inference."""
from pathlib import Path
import json
import math
import sys
import numpy as np
from scripts import systems_compound_transport as model

HOME = model.HOME
ROOT = HOME.parent
SITES = ('Michigan','Texas','Kidney')
CORE = ['lactate','malate','glutamate','pyruvate','aspartate','glutamine']
EXTRA = {'Michigan':['pg','pep','succinate','akg','serine'],
         'Texas':['pg','pep','alanine'],'Kidney':['pg','succinate','alanine','serine']}
MODES = ['reverse','amount','shape','fixed','tumors','unlinked','joint']
NEW = ['transport1002/'+name for name in MODES[:-1]]+['transport1002']
LABELS = ['identity','pooled955','single955','generator955','first','pooled','ordinary',
          'no_dispersion','full967','no_pilot','uniform','additive','no_stay','full969',
          'linear','pca','intercept','unpaired','no_reference','shifted','matched','full975',
          'calibration','raw_source','count_axis','rotate_curve','equal_sources','shared_slope',
          'direct_curve','full985','aligned','common','ungated','cycled','reference','reversed',
          'uncalibrated','full993','unpaired_gp','independent_gp','shared_risk','equal_gp',
          'one_role','root_only','squared_risk','full',*NEW]
BANKS = {
 'cumulants':'5408601f537d6b1398d764041a470757836eaa258d40b84dfd9b213a1f9b0dbb',
 'tails':'8c9e4e95b8d65deec864570499264cd35c23682d1375aba5f56bec561a255f60',
 'latent':'34a3e00ed6fe1778fdf882358f309ae147caf584d6920fd52fa5e34f5449044c',
 'percentile':'0f3bb51f27d00453bf0b506f76f350c60fe0c273e3816310ad56b4cb22011cb6',
 'convolution':'03c454e683d9a76cd25a5acb8e6aa09f974fedbe1ee45de1359cb6352f893ab6',
 'kriging':'d27f48f97a0682eb25616a888fa208b31b6ec0d8730aa11ac1fd0117c4d77597'}
GROUPS = {'field':range(52),'older':range(46),'before':range(38),'controls':range(46,52)}
DRAWS = (16384,65536)


def checked(path,pin):
    return model.b.checked(path,pin)


def read(path,pin):
    return json.loads(checked(path,pin).read_bytes())


def original(site):
    """Align the auxiliary measurements independently. Never open citrate answers."""
    base = ROOT/'2026-12-19-systems-citrate-auxiliary'
    issued = read(base/'issued.json','ea7a421fd15e2aea2ac9f15162a0e8607e6127c45294f8b6ea718e1377ed7b8c')
    with np.load(checked(base/(site+'_visible.npz'),issued['sites'][site]['inputs'])) as f:
        ids = f['ids'].tolist()
        rows = f['rows']
        extra = [f[k] for k in EXTRA[site]]
    def positions(f):
        keys = f['ids'].tolist()
        lookup = {value:i for i,value in enumerate(keys)}
        assert len(set(ids))==len(ids) and len(lookup)==len(keys)
        return [lookup[k] for k in ids]
    meta = read(ROOT/'2026-12-17-citrate-416/issued.json',
                'cd4fa3b10c82b9ff8fbfd44b789d5cdc81c04201886ccbe84fed310b8105ebe5')
    path,pin = [(Path(k),v) for k,v in meta['panels'][site]['sources'].items()
                if Path(k).name==site+'_inputs.npz'][0]
    with np.load(checked(path,pin)) as f:
        ix = positions(f)
        visible = f['x'][ix,:9]
        d = f['donors'][ix]
        tumors = f['kind'][ix]=='tumor'
    np.testing.assert_array_equal(rows,np.flatnonzero(tumors&np.isin(d,d[~tumors])))
    carbon = ROOT/'2026-12-17-citrate-carbon'
    ledger = checked(carbon/'historical.sha256','12a58221711d1061552da74f8db1e40c438b7922a15e19a48816576cfef1cb7a')
    name = site+'_visible.npz'
    pin = {line[66:]:line[:64] for line in ledger.read_text().splitlines()}[name]
    with np.load(checked(carbon/name,pin)) as f:
        g = f['g'][positions(f)]
    proxy = ROOT/'2026-12-17-citrate-proxy'
    more = read(proxy/'visible.json','e722919ed0c16249e52120b84791017706e64a8ad4eae9eb7665f7b1a631163e')
    with np.load(checked(proxy/(site+'_extra.npz'),more['panels'][site]['extra'])) as f:
        rest = [f[key][positions(f)] for key in CORE[3:]]
    compounds = []
    for z in [visible[:,:4],visible[:,4:9],g,*rest,*extra]:
        means = np.stack([z[(d==i)&~tumors].mean(0) for i in np.unique(d[rows])])
        full = np.vstack([z[rows],means])
        assert np.isfinite(full).all() and full.min()>=-1.e-12 and full.max()<=1.+1.e-12
        compounds.append(full.clip(0.,1.))
    return d[rows],rows,compounds


def distances(visible):
    """Average explicit count thresholds, using no pairwise-distance library."""
    pairs = []
    for z in visible:
        tails = np.stack([z[:,k:].sum(1) for k in range(1,z.shape[1])])
        conditional = tails[1:]/(.02+tails[0])
        pairs.append([abs(a[:,:,None]-a[:,None,:]).mean(0) for a in (tails,conditional)])
    return np.mean(pairs,axis=0)


def simplex(x):
    # Euclidean projection by bracketing the Lagrange multiplier.
    a = np.asarray(x)
    high = a.max(-1,keepdims=True)
    low = high-1.
    for _ in range(55):
        t = .5*(high+low)
        increase = np.maximum(0.,a-t).sum(-1,keepdims=True)>1.
        low,high = np.where(increase,t,low),np.where(increase,high,t)
    return np.maximum(0.,a-t)


def reconstruct(d,profiles,target):
    n = len(d)
    use = [z for j,z in enumerate(profiles) if j!=target]
    a,b = distances(use)
    r,s = distances([np.column_stack([z[:,0],np.flip(z[:,1:],axis=1)]) for z in use])
    output = profiles[target][:,1:]
    person = np.concatenate([d,np.unique(d)])
    available = output.sum(1)>0
    positive_ref = set(person[n:][available[n:]])
    available[:n] &= np.isin(d,list(positive_ref))
    q = np.full((n,7,output.shape[1]),np.nan)
    for k,mode in enumerate(MODES):
        dist = {'amount':a,'shape':.25*b,'reverse':r+s/4.}.get(mode,a+b/4.)
        K = 1.+.7*np.exp(-5.*dist)+.3*np.exp(-25.*dist)
        if mode!='unlinked':
            K += .05*(person[None,:]==person[:,None])
        for owner in set(d):
            test = np.flatnonzero(d==owner)
            retained = np.r_[d!=owner,np.full(len(person)-n,mode!='tumors')]
            train = np.flatnonzero(available & retained)
            assert len(train)>0 and not np.isin(test,train).any()
            measured = output[train]
            size = measured.sum(1)
            noise = np.ones(len(train))*.08 if mode=='fixed' else .04+.002/size
            # Direct LU solve for interpolation weights instead of regression coefficients.
            matrix = K[train][:,train]+np.diag(noise)
            weights = np.linalg.solve(matrix,K[train][:,test])
            mu = 1./output.shape[1]
            q[test,k] = weights.T@(measured/size[:,None])+(1.-weights.sum(0)[:,None])*mu
    assert np.isfinite(q).all()
    return simplex(q),available[:n]


def aggregate(d,loss,mask):
    if not mask.any(1).all():
        raise ValueError('Empty tumor')
    rows = np.stack([x[keep].mean(0) for x,keep in zip(loss,mask,strict=True)])
    return np.stack([rows[d==p].mean(0) for p in sorted(set(d))])


def resampling(n):
    draws = np.random.default_rng(286).multinomial(n,[1./n]*n,65536)
    drops = np.full((n,n),1./(n-1))
    np.fill_diagonal(drops,0.)
    w = np.vstack([np.ones(n)/n,drops,draws/n])
    freq = []
    if n==8:
        # Enumerate multiplicity vectors by decreasing count of each donor.
        def visit(remaining,columns):
            if columns==1:
                yield [remaining]
            else:
                for j in range(remaining,-1,-1):
                    for suffix in visit(remaining-j,columns-1):
                        yield [j,*suffix]
        counts = list(visit(8,8))
        freq = [math.factorial(8)//math.prod(math.factorial(m) for m in r) for r in counts]
        assert len(freq)==6435 and sum(freq)==8**8
        w = np.vstack([w,np.asarray(counts)/8.])
    return w,np.asarray(freq,dtype=np.int64)


def bounds(gain,freq,denom=None):
    if denom is not None and np.any(denom==0):
        return {side+level:None for side in ('upper','lower') for level in ('95','975','99375')}
    x = gain if denom is None else 100.*gain/denom
    order = np.argsort(x)
    v = x[order]
    if freq is not None:
        count = np.cumsum(freq[order])
    intervals = {}
    for level,alpha in [('95',.025),('975',.0125),('99375',.003125)]:
        for side,p in [('lower',alpha),('upper',1.-alpha)]:
            if freq is None:
                j = p*(len(v)-1)
                t = int(j)
                value = v[t]+(j-t)*(v[t+1]-v[t])
            else:
                value = v[np.argmax(count>=p*count[-1])]
            intervals[side+level] = value
    return intervals


def compare_record(got,expected):
    assert set(got)==set(expected)
    gap = 0.
    for key,value in expected.items():
        if isinstance(value,(str,int)) or value is None:
            assert got[key]==value,(key,got[key],value)
        else:
            err = abs(got[key]-value)
            assert err<1.e-9,(key,got[key],value)
            gap = max(gap,err)
    return gap


def contrast(site,key,idx,labels,n,values,freq,checks,omissions):
    rival = np.min(values[:,idx],axis=1)
    winner = min(idx,key=lambda j:values[0,j])
    pred = values[:,-1]
    modes = [('sample',size,slice(1+n,1+n+size),None) for size in DRAWS]
    if n==8 and key in GROUPS:
        modes.append(('exact',len(freq),slice(-len(freq),None),freq))
    assert len(omissions)==n and len(checks)==3*len(modes)
    gap,signs = 0.,[]
    prefix = dict(site=site,endpoint='TV',comparison=key)
    for i,rec in enumerate(omissions):
        a,b = rival[i+1],pred[i+1]
        gap = max(gap,compare_record(rec,dict(**prefix,omitted=i,loss=b,best=a,gain=a-b,
                                             gain02=.98*a-b,gain05=.95*a-b)))
    for k,(method,size,ix,count) in enumerate(modes):
        for j,margin in enumerate((0.,.02,.05)):
            delta = rival-pred-margin*rival
            trial = delta[ix]
            base = rival[ix]
            info = bounds(trial,count)
            pct = bounds(trial,count,base)
            worst = np.min(delta[1:1+n])
            record = dict(**prefix,method=method,draws=size,margin=margin,donors=n,
                    winner=labels[winner],competitors=len(idx),loss=pred[0],rival_loss=rival[0],
                    gain=delta[0],gain_pct=100*delta[0]/rival[0] if rival[0]>0 else None,
                    zero_draws=int(np.count_nonzero(base==0)),min_omit=worst,
                    **info,**{label+'_pct':v for label,v in pct.items()})
            gap = max(gap,compare_record(checks[3*k+j],record))
            if not j:
                signs.append([bool(min(delta[0],info['lower975'],worst)>0),bool(info['upper975']<0)])
    return gap,dict(positive=all(z[0] for z in signs),negative=any(z[1] for z in signs))


def older(site,rows,labels,valid):
    """Authenticate and combine the six prior loss archives without the scorer."""
    history = []
    for family,pin in BANKS.items():
        folder = ROOT/('2026-12-19-systems-citrate-'+family)
        components = family=='cumulants'
        ledger = read(folder/('components.json' if components else 'issued.json'),pin)
        name = site+('_components.npz' if components else '_pred.npz')
        with np.load(checked(folder/name,ledger['sites'][site]['file'])) as f:
            np.testing.assert_array_equal(f['rows'],rows)
            np.testing.assert_array_equal(f['valid'],valid)
            assert f['compounds'].tolist()==labels
            past = f['loss'][1] if components else f['aux']
            if 'conditional' in f:
                assert np.isfinite(f['conditional']).all()
            history.append(past)
    return np.concatenate(history,axis=2)


def near(x,y):
    np.testing.assert_allclose(x,y,atol=1.e-11,rtol=0.)
    return float(np.max(np.abs(x-y)))


def panel(site,issued,scored):
    d,rows,profiles = original(site)
    labels = CORE+EXTRA[site]
    n = len(np.unique(d))
    assert (len(d),n)==dict(Michigan=(15,8),Texas=(83,56),Kidney=(114,39))[site]
    new = np.zeros((len(d),len(labels),len(NEW),5))
    valid = np.empty((len(d),len(labels)),bool)
    loss = np.zeros(new.shape[:-1])
    for j,z in enumerate(profiles):
        observed = z[:len(d),1:]
        predicted,valid[:,j] = reconstruct(d,profiles,j)
        new[:,j,:,:predicted.shape[-1]] = predicted
        # The positive part equals half the L1 distance for matched total mass.
        mass = observed.sum(1)
        err = predicted*mass[:,None,None]-observed[:,None,:]
        loss[:,j] = np.maximum(0.,err).sum(2)*valid[:,j,None]
    assert (int(valid.sum()),n,len(d))==(issued['eligible'],issued['people'],issued['n'])
    with np.load(checked(HOME/(site+'_pred.npz'),issued['file'])) as f:
        assert f['names'].tolist()==NEW and f['compounds'].tolist()==labels
        np.testing.assert_array_equal(f['rows'],rows)
        np.testing.assert_array_equal(f['valid'],valid)
        pred_gap = near(new,f['pred'])
    combined = np.concatenate([older(site,rows,labels,valid),loss],axis=2)
    assert combined.shape==(len(d),len(labels),53) and not combined[~valid].any()
    assert np.isfinite(combined).all() and combined.min()>=0 and combined.max()<1.+1.e-12
    w,freq = resampling(n)
    audit = dict(prediction=pred_gap,rosters={})
    with np.load(checked(HOME/(site+'_scores.npz'),scored['file'])) as f:
        assert f['labels'].tolist()==LABELS and len(set(LABELS))==53
        audit['loss'] = near(f['loss'],combined)
        for roster in ('shared','all'):
            mask = valid.copy()
            if roster=='shared':
                mask[:,6:] = False
            donors = aggregate(d,combined,mask)
            donor_gap = near(donors,f[roster])
            values = np.einsum('ij,jk->ik',w,donors)
            stored = scored['rosters'][roster]
            rivals = {name:[k] for k,name in enumerate(LABELS[:-1])}
            rivals.update(GROUPS)
            assert set(rivals)=={r['comparison'] for r in stored['checks']}=={
                r['comparison'] for r in stored['omissions']}
            maximum = 0.
            signs = {}
            for name,ids in rivals.items():
                checks,drops = ([r for r in stored[k] if r['comparison']==name]
                                for k in ('checks','omissions'))
                error,flags = contrast(site,name,ids,LABELS,n,values,freq,checks,drops)
                maximum = max(maximum,error)
                if name in GROUPS:
                    signs[name] = flags
            audit['rosters'][roster] = dict(donor_gap=donor_gap,contrast_gap=float(maximum),
                     groups=signs,valid=int(mask.sum()),checks=len(stored['checks']),
                     omissions=len(stored['omissions']))
    return audit


def run(score,review):
    assert __debug__
    receipt = read(HOME/'scores.json',score)
    issue = read(HOME/'issued.json',receipt['issue'])
    for role,pin in [('frozen',issue['lock']),('assessment',receipt['assessment']),('review',review)]:
        model.check(role,pin)
    assert issue['study']==receipt['study']==1002
    assert issue['plan']==model.PLAN and issue['names']==NEW and issue['prior']==BANKS['kriging']
    assert set(receipt['sites'])==set(issue['sites'])==set(SITES)
    results = {}
    for site in SITES:
        results[site] = panel(site,issue['sites'][site],receipt['sites'][site])
        print(site,results[site],flush=True)
    passes = {}
    for key in ('shared','all'):
        flags = [results[s]['rosters'][key]['groups']['field'] for s in SITES]
        passes[key] = (flags[0]['positive'] and any(t['positive'] for t in flags[1:])
                       and not any(t['negative'] for t in flags))
    assert receipt['passes']==passes
    assert read(HOME/'scores.json',score)==receipt
    model.check('review',review)
    path = HOME/'verification.json'
    with path.open('x') as out:
        json.dump(dict(study=1002,score=score,review=review,issue=receipt['issue'],
                       sites=results,passes=passes,both=all(passes.values())),out,indent=2,allow_nan=False)
        out.write('\n')
    print('Verified',model.b.digest(path))


if __name__=='__main__':
    run(*sys.argv[1:])
