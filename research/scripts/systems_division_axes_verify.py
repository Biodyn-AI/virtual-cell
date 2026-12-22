"""1021. Reconstruct projected geometry, fitted changes and every paired comparison."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_division_axes as m
from scripts import systems_division_robust_verify as old
from scripts import systems_division_attention as legacy
from scripts import systems_division_population_verify as audit
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_verify as ref
from scripts.systems_division_recalibration_verify import images

assert __debug__


def check_graphs(site,packet,field,hour):
    """Recover ellipse support lengths from the squared radii and rotation matrix."""
    raw = packet['raw']
    area,s,d = raw[:,:,2:].transpose(2,0,1)
    ratio = np.exp(d)
    rectangle = np.stack((np.sqrt(area*ratio),np.sqrt(area/ratio)),axis=-1)
    if site=='Granada':
        projected = rectangle
    else:
        cos2 = .5*(1+np.divide(d,s,out=np.zeros_like(d),where=s!=0))
        major,minor = area*np.exp(s)/np.pi,area*np.exp(-s)/np.pi
        projected = 2*np.sqrt(np.stack((cos2*major+(1-cos2)*minor,cos2*minor+(1-cos2)*major),axis=-1))
    worst = 0.
    for ix in images(field,hour):
        xy = raw[ix,:,:2]
        mids = (xy[:,1:]+xy[:,:-1])/2
        for mode in ('isotropic','perpendicular','direct','unprojected','joint'):
            lengths = (rectangle if mode=='unprojected' else projected)[ix]
            scale = (lengths[:,:-1]+lengths[:,1:])/2
            velocity = (lengths[:,:-1]-lengths[:,1:])/scale
            fitted = velocity.copy()
            if mode!='direct':
                # Divide each equation by its own length, then solve four intervals together.
                length = scale.transpose(1,2,0)
                c = mids.transpose(1,2,0)
                delta = (c[...,None]-c[:,:,None,:])/(.5*(length[...,None]+length[:,:,None,:]))
                r2 = np.sum(delta**2,axis=1,keepdims=True)
                direction = np.divide(delta**2,r2,out=np.full_like(delta,.5),where=r2>0)
                if mode=='isotropic':
                    direction.fill(.5)
                if mode=='perpendicular':
                    direction = direction[:,::-1]
                adj = (2*direction*np.exp(-r2/2))*np.sqrt(length[:,:,None,:]/length[...,None])
                identity = np.eye(len(ix))
                system = identity*(1+adj.sum(-1))[...,None]-adj
                fitted = np.linalg.solve(system,velocity.transpose(1,2,0)[...,None])[...,0].transpose(2,0,1)
            cols = []
            for part in (velocity-fitted,fitted):
                v = np.maximum(-3.,np.minimum(3.,part*10))
                lo,hi = v.min(-1),v.max(-1)
                cols.extend([lo+hi,hi-lo,np.maximum(lo,0)+np.minimum(hi,0)])
            worst = max(worst,float(np.max(abs(np.stack(cols,axis=2)-packet[mode][ix]))))
    assert worst<1.e-10
    return worst


def features(site,inputs,stored,mode):
    x,p,*_ = inputs
    base = old.features(*inputs,'no_exchange')
    graph = mode if mode in ('isotropic','perpendicular','direct','unprojected') else 'joint'
    keep = [0,1,3,4] if mode=='separate' else range(6)
    cols = [stored[graph][:,t,j] for t in range(4) for j in keep]
    w = p-p*p
    terms = [v*w for v in cols]
    terms.extend([v*w*(1.-.2/(p+.1)) for v in cols])
    if mode!='shared':
        terms.extend([v*w*(-.5 if site=='Granada' else .5) for v in cols])
    return np.column_stack((base,*terms))


def rebuild(issued,countdown,boundary,transfer):
    samples,measurements,errors = {},{},{}
    packets = {}
    estimates = {}
    for site,entry in issued['sites'].items():
        name = site+'.npz'
        packet = b.load(ref.pinned(m.HOME/name,entry['file']))
        packets[site] = packet
        x,f,lag,forward,keys = b.inputs(site)
        visible = x[:,0]>=24
        train = np.flatnonzero(visible[:len(lag)])
        response = lag[train]>0
        n = len(train)
        assert train.max()<len(lag) and entry['pilot']==n
        x,f,forward = x[visible].astype(float),f[visible],forward[visible].astype(float)
        np.testing.assert_equal(packet['key'],keys)
        np.testing.assert_equal(packet['hour'],x[n:,0])
        np.testing.assert_equal(packet['field'],f[n:])
        np.testing.assert_equal(packet['birth'],x[n:,2])
        assert x[:n,0].max()==46 and x[n:,0].min()==48
        p = b.load(m.parent.previous(name))['phase'].astype(float)
        def read(mod,receipt):
            return b.load(ref.pinned(mod.HOME/name,receipt['sites'][site]['file']))
        clock = read(m.parent.parent,countdown)
        graph = read(m.parent.parent.parent,boundary)
        start = read(m.parent.parent.parent.parent,transfer)
        q = clock['prob'][list(m.parent.parent.FITS).index('joint')].copy()
        z = graph['signals'][:,:,0].copy()
        a = start['pred'][:,list(start['names']).index('transfer_joint')]
        path = m.HOME/(site+'_measurements.npz')
        measurements[site] = b.load(ref.pinned(path,entry['measurements']))
        np.testing.assert_equal(measurements[site]['raw'],m.measurements(site,x,f,keys))
        errors[site] = check_graphs(site,measurements[site],f,x[:,0])
        print(site,'geometry',errors[site],flush=True)
        samples[site] = (x,p,forward,z,q),response-p[:n],f,a
        estimates[site] = {}
        del clock,graph,start
    checks = {}
    for mode in ('isotropic','perpendicular','unprojected','direct','shared','separate','nominal','average','joint'):
        loss = 'average' if mode=='average' else ('joint' if mode=='nominal' else 'cool')
        coef = packets['Clemson20']['coef_'+mode]
        total = .1*coef
        for site,(axes,y,f,base) in samples.items():
            np.testing.assert_equal(coef,packets[site]['coef_'+mode])
            n = len(y)
            matrix = features(site,axes,measurements[site],mode)
            total += old.gradient(matrix[:n],y,f[:n],axes[0][:n,0],coef,loss)/3
            estimates[site][mode] = matrix[n:]@coef
        checks[mode] = float(np.linalg.norm(total))
        assert checks[mode]<1.e-6 and abs(checks[mode]-issued['gradient'][mode])<1.e-9
    # The objective has curvature at least 0.1 in every direction from ridge.
    # Gradient norm divided by this constant bounds distance to its minimizer.
    audit_rows = {}
    for site,shifts in estimates.items():
        packet = packets[site]
        base = samples[site][-1]
        shifts['half'] = shifts['joint']/2
        shifts['rotate'] = shifts['joint'].copy()
        for ix in images(packet['field'],packet['hour']):
            shifts['rotate'][ix] = shifts['joint'][np.roll(ix,1)]
        pred = np.stack([np.maximum(0.,np.minimum(1.,base+shifts[key.removeprefix('axes_')]))
                         for key in packet['names']],axis=1)
        error = float(abs(pred-packet['pred']).max())
        assert error<1.e-11
        audit_rows[site] = dict(geometry=errors[site],gradient=checks,beta_distance=10*max(checks.values()),forecast_error=error)
    return audit_rows


def verify(pin):
    folder = m.HOME/'assessment'
    score = json.loads(ref.pinned(folder/'scores.json',pin).read_text())
    issued = json.loads(ref.pinned(m.HOME/'issued.json',score['issued']).read_text())
    robust = m.freeze(issued['lock'])
    countdown = m.parent.freeze(robust['lock'])
    boundary = m.parent.parent.freeze(countdown['lock'])
    transfer = m.parent.parent.parent.freeze(boundary['lock'])
    def receipt(module):
        return json.loads(ref.pinned(module.parent.HOME/'issued.json',module.PRIOR).read_text())
    mature = receipt(m.parent.parent.parent.parent)
    attention = receipt(m.parent.parent.parent.parent.parent)
    recorded = receipt(legacy)
    reg = receipt(legacy.parent)
    environment = receipt(legacy.parent.parent)
    previous = receipt(legacy.parent.parent.parent)
    for rel,value in b.manifest(m.HOME/'assessment.sha256',score['assessment']).items():
        ref.pinned(Path(rel).relative_to('repo'),value)
        ref.pinned(m.HOME/rel,value)
    assert issued['lock']==score['lock'] and issued['study']==score['study']==1021
    assert issued['prior']==m.PRIOR and issued['names']==list(m.NAMES) and score['prior']==m.SCORES
    assert set(issued['sites'])==set(score['panels'])==set(b.SITES)
    review = rebuild(issued,countdown,boundary,transfer)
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
        past = b.load(ref.pinned(m.parent.parent.parent.parent.parent.HOME/name,mature['sites'][site]['file']))
        for k in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[k],past[k])
        np.testing.assert_equal(past['names'],m.parent.parent.parent.parent.parent.NAMES)
        dynamic = b.load(ref.pinned(m.parent.parent.parent.parent.HOME/name,transfer['sites'][site]['file']))
        for k in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[k],dynamic[k])
        np.testing.assert_equal(dynamic['names'],m.parent.parent.parent.parent.NAMES)
        spatial = b.load(ref.pinned(m.parent.parent.parent.HOME/name,boundary['sites'][site]['file']))
        for k in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[k],spatial[k])
        np.testing.assert_equal(spatial['names'],m.parent.parent.parent.NAMES)
        clock = b.load(ref.pinned(m.parent.parent.HOME/name,countdown['sites'][site]['file']))
        for k in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[k],clock[k])
        np.testing.assert_equal(clock['names'],m.parent.parent.NAMES)
        robust_fit = b.load(ref.pinned(m.parent.HOME/name,robust['sites'][site]['file']))
        for k in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[k],robust_fit[k])
        np.testing.assert_equal(robust_fit['names'],m.parent.NAMES)
        row = review[site]
        record = json.loads(legacy.parent.parent.parent.parent.prior.parent.previous('issued.json').read_text())
        f,h,lag,names,bank,inc,birth = audit.prior.previous.source(site,record)
        np.testing.assert_equal(packet['birth'],birth)
        duel = b.load(legacy.parent.parent.parent.parent.prior.previous(name))
        prev = b.load(legacy.parent.parent.parent.parent.previous(name))
        pop = b.load(ref.pinned(legacy.parent.parent.parent.parent.HOME/name,previous['files'][name]))
        names += ['trust_cell',*duel['names'].tolist(),*prev['names'].tolist(),
                  *pop['names'].tolist(),*env['names'].tolist(),*res['names'].tolist(),*analogue['names'].tolist(),*legacy.NAMES,*m.parent.parent.parent.parent.parent.NAMES,*m.parent.parent.parent.parent.NAMES,*m.parent.parent.parent.NAMES,*m.parent.parent.NAMES,*m.parent.NAMES,*m.NAMES[:-1]]
        prior,_,earlier = audit.roster(names[:384])
        pairs = [(i,j) for i in range(len(names)) for j in range(i+1,len(names))]
        labels = names+[names[i]+'+'+names[j] for i,j in pairs]
        index = {k:i for i,k in enumerate(labels)}
        assert len(labels)==len(index)==121771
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
                      history1014=np.r_[np.arange(461),[len(names)+i for i,(_,r) in enumerate(pairs) if r<460]],
                      history1015=np.r_[np.arange(472),[len(names)+i for i,(_,r) in enumerate(pairs) if r<471]],
                      history1017=np.r_[np.arange(483),[len(names)+i for i,(_,r) in enumerate(pairs) if r<482]],
                      refits=np.array([483,484,index['axes_isotropic+axes_perpendicular']]))
        p = np.column_stack((bank,inc,duel['pred'],prev['pred'],pop['pred'],env['pred'],res['pred'],analogue['pred'],network['pred'],past['pred'],dynamic['pred'],spatial['pred'],clock['pred'],robust_fit['pred'],packet['pred'][:,:-1]))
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
    required = ('axes_unprojected','axes_direct','axes_shared','axes_separate','axes_rotate','transfer_joint','refits')
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in both) for k in [*required,*m.NAMES[:-1]]}
    assert score['component_checks']==checks
    assert score['joint']==all(checks[k] for k in required)
    note = dict(study=1021,scores=pin,records=report,decisions=True)
    print('Verified',m.save(m.HOME/'verification.json',note),flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
