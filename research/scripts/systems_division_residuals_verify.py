"""996. Refit with independent augmented least squares and recheck all margins."""
import json
from pathlib import Path
import sys
import numpy as np

from scripts import systems_division_residuals as m
from scripts import systems_division_population_verify as audit
from scripts import systems_division_pilot as source
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_verify as ref

assert __debug__


def solve(x,y,fields):
    recordings,index,size = np.unique(fields,return_inverse=True,return_counts=True)
    wt = np.sqrt(len(y)/len(recordings)/size[index])
    matrix = np.vstack((wt[:,None]*x,np.eye(x.shape[1])))
    return np.linalg.lstsq(matrix,np.r_[wt*y,np.zeros(x.shape[1])],rcond=None)[0]


def recheck(site,packet,meta,population,env):
    file = site+'.npz'
    name = site+'_network.npz'
    block = b.load(ref.pinned(m.parent.parent.HOME/name,population['files'][name]))
    earlier = m.parent.parent.old
    files = json.loads(ref.pinned(earlier.network.HOME/'issued.json',earlier.ISSUE).read_bytes())['files']
    memory = b.load(ref.pinned(earlier.network.HOME/file,files[file]))
    p = b.load(source.previous(file))['phase']
    x,f,lag,_,key = b.inputs(site)
    keep = x[:,0]>=24
    f,h = f[keep],x[keep,0]
    target = lag[keep[:len(lag)]]>0
    n = len(target)
    assert (meta['pilot'],meta['queries'])==(n,len(key))
    assert np.array_equal(np.unique(h[:n]),np.arange(24,48,2))
    for k,j in [('field',f),('hour',h),('key',memory['key'])]:
        np.testing.assert_equal(block[k],j)
        np.testing.assert_equal(memory[k],j)
        np.testing.assert_equal(packet[k],j[n:])
        np.testing.assert_equal(env[k],j[n:])
    np.testing.assert_equal(packet['key'],key)
    np.testing.assert_equal(packet['names'],m.NAMES)
    def row(q):
        return np.sum(q[:,:,2:],axis=(0,2),dtype=float)/2
    z = np.stack([row(q)-p for q in [*block['prob'],env['replacement'],memory['prob'][0]]],axis=1)
    # Weight a complete group mean equally for every row of the same image.
    _,idx,size = np.unique(np.column_stack((f,h)),axis=0,return_inverse=True,return_counts=True)
    centers = np.column_stack([np.bincount(idx,weights=col)/size for col in z.T])[idx]
    residual = target-p[:n]
    average = (np.bincount(idx[:n],weights=residual,minlength=len(size))/size)[idx[:n]]
    gap = 0.
    def fitted(tag,design,y):
        nonlocal gap
        forecasts = []
        for label,valid in [('early',h[:n]<=34),('late',h[:n]>=36),('pooled',h[:n]>=24)]:
            coef = solve(design[:n][valid],y[valid],f[:n][valid])
            gap = max(gap,abs(coef-meta['coef'][tag+'_'+label]).max())
            forecasts.append(design[n:]@coef)
        a,c = forecasts[:2]
        same = np.maximum(0,np.minimum(a,c))+np.minimum(0,np.maximum(a,c))
        return (*forecasts,same)
    level = fitted('level',centers,average)
    cell = fitted('cell',z-centers,residual-average)
    both = fitted('together',z,residual)[3]
    partial = (fitted('omit_level',centers[:,1:],average)[3]+
               fitted('omit_cell',(z-centers)[:,1:],residual-average)[3])
    shuffled = cell[3].copy()
    for ix in audit.prior.frames(f[n:],h[n:]):
        shuffled[ix] = cell[3][ix[np.arange(len(ix))-1]]
    early,late,pooled,joint = [a+c for a,c in zip(level,cell)]
    controls = np.column_stack((both,pooled,level[3],cell[3],level[3]+shuffled,early,late,
                                joint,-joint,partial,joint))
    a = env['pred'][:,env['names'].tolist().index('environment_anchor'),None]
    cap = np.minimum(a,1.-a)/2
    bounded = np.maximum(-cap,np.minimum(cap,controls))
    bounded[:,7] *= 2.
    max_error = np.max(np.abs(a+bounded/2-packet['pred']))
    assert gap<1.e-9 and max_error<1.e-10,(gap,max_error)
    return dict(coefficient=gap,forecast=max_error)

def verify(pin):
    folder = m.HOME/'assessment'
    score = json.loads(ref.pinned(folder/'scores.json',pin).read_text())
    issued = json.loads(ref.pinned(m.HOME/'issued.json',score['issued']).read_text())
    environment,previous = m.freeze(issued['lock'])
    for rel,value in b.manifest(m.HOME/'assessment.sha256',score['assessment']).items():
        ref.pinned(Path(rel).relative_to('repo'),value)
        ref.pinned(m.HOME/rel,value)
    assert issued['lock']==score['lock'] and issued['study']==score['study']==996
    assert issued['prior']==m.PRIOR and issued['names']==list(m.NAMES) and score['prior']==m.SCORES
    assert set(issued['sites'])==set(score['panels'])==set(b.SITES)
    report = {}
    for site in b.SITES:
        name = site+'.npz'
        packet = b.load(ref.pinned(m.HOME/name,issued['sites'][site]['file']))
        env = b.load(ref.pinned(m.parent.HOME/name,environment['sites'][site]['file']))
        row = recheck(site,packet,issued['sites'][site],previous,env)
        record = json.loads(m.parent.parent.prior.parent.previous('issued.json').read_text())
        f,h,lag,names,bank,inc,birth = audit.prior.previous.source(site,record)
        np.testing.assert_equal(packet['birth'],birth)
        duel = b.load(m.parent.parent.prior.previous(name))
        prev = b.load(m.parent.parent.previous(name))
        pop = b.load(ref.pinned(m.parent.parent.HOME/name,previous['files'][name]))
        names += ['trust_cell',*duel['names'].tolist(),*prev['names'].tolist(),
                  *pop['names'].tolist(),*env['names'].tolist(),*m.NAMES[:-1]]
        prior,_,earlier = audit.roster(names[:384])
        pairs = [(i,j) for i in range(len(names)) for j in range(i+1,len(names))]
        labels = names+[names[i]+'+'+names[j] for i,j in pairs]
        index = {k:i for i,k in enumerate(labels)}
        assert len(labels)==len(index)==82621
        mapping = np.array([index[k] for k in prior])
        fields = {k:mapping[v] for k,v in earlier.items()}
        fields.update(full=np.arange(len(labels)),singles=np.arange(len(names)),
                      history994=np.r_[mapping,index['population_joint']],
                      history995=np.r_[np.arange(396),[len(names)+i for i,(_,r) in enumerate(pairs) if r<395]],
                      refits=np.array([396,397,index['residuals_together+residuals_pooled']]))
        p = np.column_stack((bank,inc,duel['pred'],prev['pred'],pop['pred'],env['pred'],packet['pred'][:,:-1]))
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
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in both) for k in ['environment_anchor',*m.NAMES[:-1]]}
    assert score['component_checks']==checks
    assert score['joint']==all(checks[k] for k in ('environment_anchor','residuals_level','residuals_cell',
                              'residuals_rotate','residuals_together','residuals_pooled'))
    note = dict(study=996,scores=pin,records=report,decisions=True)
    print('Verified',m.save(m.HOME/'verification.json',note),flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
