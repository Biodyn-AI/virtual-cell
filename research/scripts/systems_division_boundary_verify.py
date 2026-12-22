"""1014. Rebuild conservative corrections, independently refit, and replay every paired test."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_division_boundary as m
from scripts import systems_division_attention as legacy
from scripts import systems_division_population_verify as audit
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_verify as ref
from scripts.systems_division_recalibration_verify import images

assert __debug__


def reconstruct(x,f,xy,seq):
    """Solve for the exchange terms directly using the measured proportional differences."""
    centers = xy[:,None,:]-seq[:,:,2:]*np.exp(.5*x[:,15]-.5*x[:,13])[:,None,None]
    out = np.empty((len(x),4,6))
    for ix in images(f,x[:,0]):
        size = len(ix)
        for t in range(4):
            new,old = np.exp(seq[ix,t:t+2,0]).T
            mean = (new+old)/2
            g = (new-old)/mean
            pos = centers[ix,t:t+2].mean(1)
            dx,dy = pos.T
            d2 = np.subtract.outer(dx,dx)**2+np.subtract.outer(dy,dy)**2
            side = np.sqrt(mean)
            w = np.outer(side,side)*np.exp(-np.pi/2*d2/np.add.outer(side,side)**2)
            np.fill_diagonal(w,0)
            degree = w.sum(0)
            operator = np.diag(degree)-w
            uniform = np.eye(size)-np.full_like(w,1./size)
            uniform *= np.sum(w)/max(size-1,1)
            for k,L in enumerate((operator,np.diag(degree),uniform,operator/4,operator*4)):
                e = np.linalg.solve(np.diag(mean)+L,L@g)
                if k!=1:
                    assert abs(mean@e)<=1.e-10*mean.sum()
                out[ix,t,k] = e
        out[ix,:,5] = out[np.roll(ix,1),:,0]
    return out


def matrix(x,p,n,seq,signal,mode):
    weights = p-p**2
    risk = 1.-.2/(p+.1)
    adjust = [np.ones(len(p)),x[:,2],np.clip(x[:,1],0.,24.)/12,risk,x[:,13],x[:,14]]
    rows = []
    order = ['joint','diagonal','uniform','quarter','quadruple','rotate']
    col = order.index(mode) if mode in order else 0
    for t in range(4):
        da,ds = (seq[:,t,:2]-seq[:,t+1,:2]).T
        a = (20*np.tanh(da/2)).clip(-3,3)
        s = (10*ds).clip(-3,3)
        e = (10*signal[:,t,col]).clip(-3,3)
        if t==0 or mode!='latest':
            rows.extend([e,abs(e),a*e,s*e,risk*e])
        for v in (a,s):
            adjust.extend([v,v**2,abs(v)])
    raw = np.array(rows).T*weights[:,None]
    if mode=='direct':
        return raw
    nuisance = np.array(adjust).T*weights[:,None]
    extended = np.vstack([nuisance[:n],np.eye(len(adjust))])
    response = np.vstack([raw[:n],np.zeros((len(adjust),len(rows)))])
    return raw-nuisance@np.linalg.lstsq(extended,response,rcond=None)[0]


def samples(site,meta,issued):
    x,f,keys,xy,seq,lag,p = m.observations(site)
    n = len(lag)
    visible,field,pilot,_,query = b.inputs(site)
    take = visible[:,0]>=24
    np.testing.assert_equal(visible[take],x)
    np.testing.assert_equal(field[take],f)
    np.testing.assert_equal(pilot[take[:len(pilot)]],lag)
    np.testing.assert_equal(keys[n:],query)
    assert meta['pilot']==n and meta['queries']==len(query)
    np.testing.assert_equal(np.unique(x[:,0]),np.arange(24,72,2))
    for key,value in [('key',query),('field',f[n:]),('birth',x[n:,2]),('hour',x[n:,0])]:
        np.testing.assert_equal(issued[key],value)
    signal = reconstruct(x,f,xy,seq)
    gap = float(np.max(abs(signal-issued['signals'])))
    assert gap<1.e-10
    print(site,'Signal gap',gap,flush=True)
    return (x,p,n,seq,signal),(lag>0).astype(float)-p[:n],gap


def rebuild(issued,transfer):
    packets,anchors = [],[]
    for site,entry in issued['sites'].items():
        name = site+'.npz'
        packets.append(b.load(ref.pinned(m.HOME/name,entry['file'])))
        old = b.load(ref.pinned(m.parent.HOME/name,transfer['sites'][site]['file']))
        anchors.append(old['pred'][:,list(old['names']).index('transfer_joint')])
    panels,errors,gaps = zip(*(samples(k,meta,file) for (k,meta),file in
                               zip(issued['sites'].items(),packets,strict=True)))
    risks = [{} for _ in panels]
    worst = 0.
    for mode in ('diagonal','uniform','quarter','quadruple','rotate','direct','latest','joint'):
        features = [matrix(*panel,mode) for panel in panels]
        d = features[0].shape[1]
        # Fit the dense augmented design explicitly including penalty rows.
        design = np.zeros((sum(map(len,errors))+4*d,4*d))
        offset = 0
        for i,(y,v) in enumerate(zip(errors,features),1):
            ix = slice(offset,offset+len(y))
            design[ix,:d] = design[ix,d*i:d*(i+1)] = v[:len(y)]
            offset += len(y)
        design[offset:] = np.diag(np.sqrt(np.repeat([50.,200.,200.,200.],d)))
        target = np.concatenate([*errors,np.zeros(4*d)])
        beta = np.linalg.lstsq(design,target,rcond=None)[0].reshape(4,d)
        del design
        for i,(y,v,packet) in enumerate(zip(errors,features,packets)):
            worst = max(worst,float(abs(packet['fit_'+mode]-beta).max()))
            scored = v[len(y):]@beta.T
            risks[i][mode] = scored[:,0]+scored[:,i+1]
            if mode=='joint':
                risks[i].update(reverse=-risks[i][mode],twice=risks[i][mode],common=scored[:,0])
    assert worst<1.e-10
    review = {}
    for site,delta,a,gap,packet in zip(b.SITES,risks,anchors,gaps,packets):
        forecast = []
        bound = np.minimum(a,1.-a)/4
        for label in packet['names']:
            key = label.removeprefix('boundary_')
            forecast.append(a+(2 if key=='twice' else 1)*np.clip(delta[key]/2,-bound,bound))
        error = float(abs(packet['pred']-np.array(forecast).T).max())
        assert error<1.e-10
        review[site] = dict(signal_error=gap,fit_error=worst,forecast_error=error)
    return review


def verify(pin):
    folder = m.HOME/'assessment'
    score = json.loads(ref.pinned(folder/'scores.json',pin).read_text())
    issued = json.loads(ref.pinned(m.HOME/'issued.json',score['issued']).read_text())
    transfer = m.freeze(issued['lock'])
    # The recursive freeze above checks each model once. Load its signed receipts.
    def receipt(module):
        return json.loads(ref.pinned(module.parent.HOME/'issued.json',module.PRIOR).read_text())
    mature = receipt(m.parent)
    attention = receipt(m.parent.parent)
    recorded = receipt(legacy)
    reg = receipt(legacy.parent)
    environment = receipt(legacy.parent.parent)
    previous = receipt(legacy.parent.parent.parent)
    for rel,value in b.manifest(m.HOME/'assessment.sha256',score['assessment']).items():
        ref.pinned(Path(rel).relative_to('repo'),value)
        ref.pinned(m.HOME/rel,value)
    assert issued['lock']==score['lock'] and issued['study']==score['study']==1014
    assert issued['prior']==m.PRIOR and issued['names']==list(m.NAMES) and score['prior']==m.SCORES
    assert set(issued['sites'])==set(score['panels'])==set(b.SITES)
    review = rebuild(issued,transfer)
    report = {}
    for site in b.SITES:
        name = site+'.npz'
        packet = b.load(ref.pinned(m.HOME/name,issued['sites'][site]['file']))
        env = b.load(ref.pinned(legacy.parent.parent.parent.HOME/name,environment['sites'][site]['file']))
        res = b.load(ref.pinned(legacy.parent.parent.HOME/name,reg['sites'][site]['file']))
        analogue = b.load(ref.pinned(legacy.parent.HOME/name,recorded['sites'][site]['file']))
        for k in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[k],analogue[k])
        np.testing.assert_equal(packet['names'],m.NAMES)
        network = b.load(ref.pinned(legacy.HOME/name,attention['sites'][site]['file']))
        for k in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[k],network[k])
        np.testing.assert_equal(network['names'],legacy.NAMES)
        past = b.load(ref.pinned(m.parent.parent.HOME/name,mature['sites'][site]['file']))
        for k in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[k],past[k])
        np.testing.assert_equal(past['names'],m.parent.parent.NAMES)
        dynamic = b.load(ref.pinned(m.parent.HOME/name,transfer['sites'][site]['file']))
        for k in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[k],dynamic[k])
        np.testing.assert_equal(dynamic['names'],m.parent.NAMES)
        row = review[site]
        record = json.loads(legacy.parent.parent.parent.parent.prior.parent.previous('issued.json').read_text())
        f,h,lag,names,bank,inc,birth = audit.prior.previous.source(site,record)
        np.testing.assert_equal(packet['birth'],birth)
        duel = b.load(legacy.parent.parent.parent.parent.prior.previous(name))
        prev = b.load(legacy.parent.parent.parent.parent.previous(name))
        pop = b.load(ref.pinned(legacy.parent.parent.parent.parent.HOME/name,previous['files'][name]))
        names += ['trust_cell',*duel['names'].tolist(),*prev['names'].tolist(),
                  *pop['names'].tolist(),*env['names'].tolist(),*res['names'].tolist(),*analogue['names'].tolist(),*legacy.NAMES,*m.parent.parent.NAMES,*m.parent.NAMES,*m.NAMES[:-1]]
        prior,_,earlier = audit.roster(names[:384])
        pairs = [(i,j) for i in range(len(names)) for j in range(i+1,len(names))]
        labels = names+[names[i]+'+'+names[j] for i,j in pairs]
        index = {k:i for i,k in enumerate(labels)}
        assert len(labels)==len(index)==106030
        mapping = np.array([index[k] for k in prior])
        fields = {k:mapping[v] for k,v in earlier.items()}
        fields.update(full=np.arange(len(labels)),singles=np.arange(len(names)),
                      history994=np.r_[mapping,index['population_joint']],
                      history995=np.r_[np.arange(396),[len(names)+i for i,(_,r) in enumerate(pairs) if r<395]],
                      history996=np.r_[np.arange(407),[len(names)+i for i,(_,r) in enumerate(pairs) if r<406]],
                      history1000=np.r_[np.arange(417),[len(names)+i for i,(_,r) in enumerate(pairs) if r<416]],
                      history1001=np.r_[np.arange(428),[len(names)+i for i,(_,r) in enumerate(pairs) if r<427]],
                      history1007=np.r_[np.arange(439),[len(names)+i for i,(_,r) in enumerate(pairs) if r<438]],
                      history1010=np.r_[np.arange(450),[len(names)+i for i,(_,r) in enumerate(pairs) if r<449]],
                      refits=np.array([450,451,index['boundary_diagonal+boundary_uniform']]))
        p = np.column_stack((bank,inc,duel['pred'],prev['pred'],pop['pred'],env['pred'],res['pred'],analogue['pred'],network['pred'],past['pred'],dynamic['pred'],packet['pred'][:,:-1]))
        del bank
        print(site,row,flush=True)
        for tag in ('all','resolved'):
            item = site+'_'+tag+'.npz'
            saved = b.load(ref.pinned(folder/item,score['files'][item]))
            row[tag] = audit.prior.probabilities(f,h,lag,p,packet['pred'][:,-1],tag,saved,
                                                 score['panels'][site][tag],names,labels,fields)
            print(site,tag,row[tag],flush=True)
            del saved
        report[site] = row
        del p
    both = [score['panels'][k]['all']['comparisons'] for k in ('Clemson20','Granada')]
    assert score['passed']==all(t['full']['absolute']['99375'][0]>0 and t['full']['omission'][0]>0 and
                               t['assignment']['absolute']['975'][0]>0 for t in both)
    required = ('boundary_rotate','boundary_reverse','transfer_joint','refits')
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in both) for k in [*required,*m.NAMES[:-1]]}
    assert score['component_checks']==checks
    assert score['joint']==all(checks[k] for k in required)
    note = dict(study=1014,scores=pin,records=report,decisions=True)
    print('Verified',m.save(m.HOME/'verification.json',note),flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
