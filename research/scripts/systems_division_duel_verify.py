"""986. Check stationarity, cell probabilities and the complete two-task evaluation."""
import json
import sys
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit,logit
from scripts import systems_division_duel as m
from scripts import systems_division_trust_score as previous
from scripts import systems_division_alerts_verify as hits
from scripts import systems_division_renewal_verify as ref
from scripts import systems_division_renewal as b
from scripts import systems_division_pilot as calibration

assert __debug__


def frames(f,h):
    order = np.argsort(f.astype(np.int64)*100+h,kind='stable')
    cut = (np.diff(f[order])!=0)|(np.diff(h[order])!=0)
    return np.split(order,np.where(cut)[0]+1)


def link(p):
    z = p.clip(1.e-5,1.-1.e-5)
    return np.log(z)-np.log1p(-z)


def gradient(x,p,f,h,y,mode):
    """Differentiate with respect to the cell scores, then project back onto the design."""
    _,ix,size = np.unique(f,return_counts=True,return_inverse=True)
    wt = (len(y)/len(size))/size[ix]
    base = link(p)
    if mode=='rows':
        return lambda beta:x.T@(wt*(expit(base+x@beta)-y)),len(y)
    if mode in ('nonrecurrent','no_history'):
        x = x.copy()
        for start in [0,16]:
            omit = slice(start+3,start+6) if mode=='nonrecurrent' else slice(start+6,start+16)
            x[:,omit] = 0.
    score = np.ones_like(p) if mode=='uniform' else .1+p/(.05+p)
    a,c,w = [],[],[]
    for cells in frames(f,h):
        active,inactive = np.where(y[cells,None] & (~y[cells])[None,:])
        a.append(cells[active])
        c.append(cells[inactive])
        w.append(np.full(len(active),wt[cells[0]]/sum(score[cells])))
    left,right = np.hstack(a),np.hstack(c)
    weight = np.hstack(w)*score[left]*score[right]
    weight *= y.sum()/weight.sum()
    def derivative(beta):
        value = base+x@beta
        residual = weight*expit(value[right]-value[left])
        diff = np.bincount(right,weights=residual,minlength=len(y))
        diff -= np.bincount(left,weights=residual,minlength=len(y))
        return x.T@diff
    return derivative,len(left)


def correct(a,delta):
    z = np.log(a/(1-a))+delta
    root = brentq(lambda t:expit(z+t).sum()-a.sum(),-16.,16.,xtol=1.e-14)
    return expit(z+root)


def order(score,a):
    # Reassign probabilities to ranks, collapsing ties with equal weight.
    _,idx,count = np.unique(score,return_inverse=True,return_counts=True)
    return (np.add.reduceat(np.sort(a),np.r_[0,count.cumsum()[:-1]])/count)[idx]


def boundary(site,number,issued,packet,recurrent,gradients):
    x,f,lag,_,key = b.inputs(site)
    old = b.load(calibration.previous(site+'.npz'))
    entry = issued['sites'][site]
    y = lag[x[:len(lag),0]>=24]>0
    use = x[:,0]>=24
    n = len(y)
    assert (entry['pilot'],entry['events'],entry['queries'])==(n,int(sum(y)),len(key))
    x,f = x[use],f[use]
    h = x[:,0]
    assert np.array_equal(np.unique(h[:n]),np.arange(24,48,2)) and np.array_equal(np.unique(h[n:]),np.arange(48,72,2))
    for k,j in [('field',f),('hour',h)]:
        np.testing.assert_equal(recurrent[k],j)
        np.testing.assert_equal(packet[k],j[n:])
    for value in [old['key'],packet['key'],recurrent['key'][n:]]:
        np.testing.assert_equal(value,key)
    np.testing.assert_equal(packet['birth'],x[n:,2])
    p = old['phase']
    g = old['raw'][:,1]
    neural = recurrent['prob'][0].mean(0,dtype=float)
    r = neural[:,2:].sum(1)
    columns = [link(p),link((1-g)*old['raw'][:,0]),link(g),link(r),link(neural[:,1]),
               (neural[:,2]+neural[:,3])/r,np.log1p(x[:,1])]
    columns.extend(x[:,k] for k in (2,6,13,14,17,18,23,24,25))
    # Raw geometry is float32. Match the design's float64 pilot moments.
    columns = [np.asarray(v,dtype=float) for v in columns]
    columns += [v*p/(p+.05) for v in columns]
    design = np.array([np.clip((v-v[:n].mean())/max(.1,v[:n].std()),-4.,4.) for v in columns]).T
    models = issued['fits']['local'][number]
    error = 0.
    for mode in ('joint','uniform','nonrecurrent','no_history','rows'):
        grad,total = gradient(design[:n],p[:n],f[:n],h[:n],y,mode)
        center = np.array(issued['fits']['shared'][mode])
        gradients[mode] += grad(center)*np.sqrt(64/y.sum())
        beta = np.array(models[mode])
        error = max(error,np.max(abs(grad(beta)+64*(beta-center))))
        if mode=='joint':
            assert total==issued['fits']['pairs'][number]
            local = np.array(models['local'])
            np.testing.assert_equal(center,models['common'])
            error = max(error,np.max(abs(grad(local)+64*local)))
    assert error<1.e-6
    terms = {k:np.clip(design[n:]@beta,-2,2)/2 for k,beta in models.items()}
    a = packet['base']
    recomputed = np.empty_like(packet['pred'])
    for ix in frames(f[n:],h[n:]):
        levels = a[ix]
        d = terms['joint'][ix]
        predictions = {k:correct(levels,v[ix]) for k,v in terms.items()}
        predictions.update(rotate=correct(levels,np.roll(d,1)),full=correct(levels,2*d),
                           free=expit(logit(levels)+d),phase=correct(p[n:][ix],d),
                           order=order(predictions['joint'],levels),levels=order(levels,predictions['joint']))
        recomputed[ix] = np.column_stack([predictions[name[5:]] for name in packet['names']])
    gap = abs(recomputed-packet['pred']).max()
    assert gap<1.e-10,gap
    return dict(local_gradient=error,forecast=gap)


def roster(names):
    assert len(set(names))==len(names)==361
    pairs = [(i,j) for i in range(len(names)) for j in range(i+1,len(names))]
    labels = names+[names[i]+'+'+names[j] for i,j in pairs]
    index = {k:i for i,k in enumerate(labels)}
    before,_,old = hits.roster(names[:348],previous)
    assert before[-1]==names[348]=='trust_cell'
    fields = dict(full=np.arange(len(labels)),singles=np.arange(len(names)),original=np.arange(26),
                  public=np.arange(24,26))
    ends = ['renewal','pose_pulse','event_survival','cal_time','incidence','history_hazard','context_odds',
            'recal_distribution','pilot_support','jump_state','surprise_state','neighborhood_field',
            'cardinality_joint','memory_joint','trust_cell']
    numbers = [876,884,890,896,907,922,932,938,944,949,954,966,976,978,981]
    fields['history395'] = np.r_[np.arange(202),[len(names)+k for k,(_,j) in enumerate(pairs) if j<202]]
    for study,last in zip(numbers,ends,strict=True):
        j = names.index(last)
        fields['history'+str(study)] = np.r_[np.arange(j+1),[len(names)+k for k,(_,r) in enumerate(pairs) if r<j]]
    fields['local'] = np.array([index[before[c]] for c in old['local']])
    assert len(labels)==65341 and len(fields['history981'])==60727
    assert {labels[j] for j in fields['history981']}==set(before)
    return fields,labels,pairs


def probabilities(f,h,lag,p,own,mask,archive,info,names,labels,fields):
    units,proposed,chance,loss,take,_,_ = ref.records(f,h,lag,p,own,mask)
    np.testing.assert_equal(archive['labels'],labels)
    np.testing.assert_equal(archive['units'],units)
    assert (len(take),len(units),int((lag[take]>0).sum()),int((lag[take]<0).sum()),len(labels))==(
        info['n'],info['units'],info['events'],info['interruptions'],info['rivals'])
    gap = max(abs(loss-archive['loss']).max(),abs(chance-archive['chance']).max(),
              abs(proposed-archive['candidate']).max())
    assert gap<2.e-12
    means = loss.mean(0)
    assert (means<proposed.mean()-1.e-14).sum()<info['rank']<=(means<=proposed.mean()+1.e-14).sum()+1
    # Maximize negative loss to obtain the independent minimum on every draw.
    n = len(units)
    neg = -np.column_stack((loss,proposed))/1000
    point,omitted,draws,mass = hits.reselect(neg,np.ones(n),-chance/1000,fields,len(names))
    assert int(mass.sum())==info['draws']
    keys = [*names,*fields,'assignment']
    assert set(keys)==set(info['comparisons'])==set(archive['comparisons'])
    sequence = archive['comparisons'].tolist()
    np.testing.assert_allclose(omitted,archive['omissions'][:,[sequence.index(k) for k in keys]],rtol=0.,atol=2.e-12)
    if n==275:
        samples = np.random.default_rng(876).multinomial(n,[1/n]*n,16384)/n
    else:
        samples,_ = ref.exact_counts(n)
    nominee = samples@proposed
    errors = [abs(info['nominee']-proposed.mean())]
    for j,key in enumerate(keys):
        v = info['comparisons'][key]
        errors.extend([abs(v['gain']-point[j]),abs(v['brier']-proposed.mean()-point[j]),
                       abs(v['pct']-100*point[j]/v['brier']),
                       abs(min(omitted[:,j])-v['omission'][0]),abs(max(omitted[:,j])-v['omission'][1])])
        if key!='assignment':
            ix = labels.index(v['winner'])
            assert ix in fields.get(key,[j])
            errors.append(abs(means[ix]-v['brier']))
        delta = draws[:,j]
        rival = delta+nominee
        zero = int(mass[rival<1.e-14].sum())
        assert v['undefined']==zero
        for tag in ('absolute','relative'):
            if tag=='relative' and zero:
                assert v[tag] is None
                continue
            bounds = hits.limits(delta if tag=='absolute' else 100*delta/rival,mass)
            for k,values in bounds.items():
                errors.append(abs(np.array(values)-v[tag][k]).max())
    worst = max(errors)
    assert worst<1.e-8,worst
    return dict(records=gap,numeric=worst,contrasts=len(keys),rank=info['rank'])


def reviews(f,h,lag,p,own,names,labels,pairs,fields,saved,info):
    np.testing.assert_equal(saved['labels'],labels+['duel_joint'])
    groups = {k:fields[k] for k in ('full','singles','original','public','local','history981')}
    rates = 1000*(saved['found'][:,:-1]/saved['counts'][:,None]).mean(0)
    selected = hits.pair_sample(rates,groups,len(names))
    check = hits.count_images(f,h,lag,p,own,[pairs[i-len(names)] for i in selected])
    for key in ('units','counts','events','alerts','chance'):
        np.testing.assert_allclose(check[key],saved[key],atol=1.e-10,rtol=0.)
    cols = [*range(len(names)),*selected,len(labels)]
    gap = abs(saved['found'][:,cols]-check['found']).max()
    assert gap<1.e-10
    return dict(pairs=selected,max_error=gap,**hits.compare(info,saved,names,labels,groups))


def verify(pin):
    folder = m.HOME/'assessment'
    score = json.loads(ref.pinned(folder/'scores.json',pin).read_text())
    issued = json.loads(ref.pinned(m.HOME/'issued.json',score['issued']).read_text())
    net = m.freeze(issued['lock'])
    assert issued['lock']==score['lock'] and issued['study']==score['study']==986
    assert issued['prior']==m.PRIOR and issued['names']==list(m.NAMES)
    assert set(issued['sites'])==set(score['panels'])==set(score['reviews'])==set(b.SITES)
    grad = {k:64*np.array(v) for k,v in issued['fits']['shared'].items()}
    report = {}
    for number,site in enumerate(b.SITES):
        path = site+'.npz'
        packet = b.load(ref.pinned(m.HOME/path,issued['sites'][site]['file']))
        neural = b.load(ref.pinned(m.parent.parent.network.HOME/path,net['files'][path]))
        np.testing.assert_equal(packet['names'],m.NAMES)
        row = boundary(site,number,issued,packet,neural,grad)
        print(site,row,flush=True)
        del neural
        f,h,lag,names,bank,inc,birth = previous.source(site,json.loads(m.previous('issued.json').read_text()))
        for k,value in [('field',f),('hour',h),('birth',birth),('base',bank[:,names.index('pilot_support')])]:
            np.testing.assert_equal(packet[k],value)
        names += ['trust_cell',*m.NAMES[:-1]]
        fields,labels,pairs = roster(names)
        p = np.column_stack((bank,inc,packet['pred'][:,:-1]))
        del bank
        own = packet['pred'][:,-1]
        for tag in ('all','resolved','alerts'):
            item = site+'_'+tag+'.npz'
            saved = b.load(ref.pinned(folder/item,score['files'][item]))
            if tag=='alerts':
                info = score['reviews'][site]
                assert score['files'][item]==info['file']
                row[tag] = reviews(f,h,lag,p,own,names,labels,pairs,fields,saved,info)
            else:
                row[tag] = probabilities(f,h,lag,p,own,tag,saved,score['panels'][site][tag],names,labels,fields)
            print(site,tag,row[tag]['contrasts'],flush=True)
            del saved
        report[site] = row
        del p
    common = max(float(np.max(abs(v))) for v in grad.values())
    assert common<1.e-6
    sites = ['Clemson20','Granada']
    both = [score['panels'][k]['all']['comparisons'] for k in sites]
    assert score['passed']==all(t['full']['absolute']['99375'][0]>0 and t['full']['omission'][0]>0 and
                               t['assignment']['absolute']['975'][0]>0 for t in both)
    assert score['hit']==all(score['reviews'][k]['comparisons']['full']['bounds']['975'][0]>0 for k in sites)
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in both) for k in ['pilot_support','trust_cell',*m.NAMES[:-1]]}
    assert score['component_checks']==checks
    assert score['joint']==all(checks[k] for k in ('pilot_support','trust_cell','duel_local','duel_common',
                            'duel_uniform','duel_nonrecurrent','duel_no_history','duel_rows','duel_rotate'))
    note = dict(study=986,scores=pin,records=report,shared_gradient=common,decisions=True)
    print('Verified',m.save(m.HOME/'verification.json',note),flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
