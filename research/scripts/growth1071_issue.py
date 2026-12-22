"""Learn historical error as a function of dose response and local donor support."""
from pathlib import Path
import sys
import numpy as np
from scripts import growth1069 as components
from scripts import growth1052 as records
from scripts.growth1063_issue import digest,write

PLAN = '2788fd186596193e0af035fac651d64cbadcdeb2b788c1db957e3fb413409790'
PARENT = 'e611be74dc9e19c14a7cc061f1494deddae86700f5e8aecde10a5125fe1e2518'
NAMES = [s+'1071' for s in ('no_error','equal','linear','no_neural','full','reverse','no_cal',
                             'opposite','plain','profile')]
HISTORY = ['tangent1063','uniform1057','unshrunk1052']


def lock(root,kind,pin):
    if not __debug__:
        raise RuntimeError('Assertions required')
    assert digest(Path('docs/growth1071_plan.md'))==PLAN
    manifest = root/(kind+'.sha256')
    assert digest(manifest)==pin
    for line in manifest.read_text().splitlines():
        h,name = line.split('  ',1)
        assert digest(Path(name))==digest(root/'repo'/name)==h


def canonical(q):
    z = q.copy()
    a,b = q[:,:3],q[:,3:6]
    swap = (a[:,1]>b[:,1])|((a[:,1]==b[:,1])&((a[:,0]>b[:,0])|
           ((a[:,0]==b[:,0])&(a[:,2]>b[:,2]))))
    z[swap,:3],z[swap,3:6] = b[swap],a[swap]
    z[:,6:9] = np.sort(z[:,6:9],axis=1)
    return z


def expand(z):
    i,j = np.triu_indices(16)
    return np.column_stack([np.ones(len(z)),z,z[:,i]*z[:,j]])


def solve(x,y,base):
    y = y.clip(-20.,20.)
    penalty = np.diag(np.r_[50.,np.full(16,500.),np.full(136,5000.)][:x.shape[1]])
    weight = base
    for _ in range(4):
        gram = (x.T*weight)@x
        beta = np.linalg.solve(gram+penalty,x.T@(y*weight))
        weight = base*6./np.maximum(6.,abs(x@beta-y))
    return beta


def compose(starts,cal,increments,counts,corr):
    size = counts[:,0]+counts[:,1]
    day = counts[:,0]+counts[:,2]+counts[:,4]
    w,d = size/(size+24.),day/(day+24.)
    low = starts[:,0]
    high = .5*(starts[:,1]+starts[:,2])
    a,b = cal[:,1:].T
    # Zero, full, then the nine historical neural increments in 1069.
    assert components.NAMES[3:5]==['neutral','twice']
    net = .5*(increments[:,5]+increments[:,6])
    start = low+w*(high-low)
    change = a+d*(b-a)
    q,l = corr.T
    z = start+change+net
    return np.column_stack([z,.5*(low+high+a+b)+net+.25*q,z+.25*l,start+change+.25*q,
                            z+q,high+w*(low-high)+b+d*(a-b)+net+.25*q,start+net+.25*q,
                            z-.25*q,starts.mean(1)+net,z+.25*q]),np.column_stack([w,d])


def issue(root,pin):
    lock(root,'issue',pin)
    assert digest(Path('results/growth1063_issued.json'))==PARENT
    files = {}
    for site,dev,held,residual in components.archive.calibration():
        train = records.packet(site,'development')
        test = records.packet(site,'held')
        np.testing.assert_array_equal(dev.center,train['ids'])
        np.testing.assert_array_equal(held.center,test['ids'])
        x = canonical(train['query'])
        center,scale = x.mean(0),x.std(0).clip(min=.1)
        phi = expand(((x-center)/scale).clip(-4.,4.))
        mass = len(dev)/dev.pair.nunique()/dev.groupby('pair').pair.transform('size').to_numpy()
        quadratic = solve(phi,residual,mass)
        linear = solve(phi[:,:17],residual,mass)
        z = expand(((canonical(test['query'])-center)/scale).clip(-4.,4.))
        corrections = np.column_stack([z@quadratic,z[:,:17]@linear]).clip(-6.,6.)
        starts,cal,neural,tangent = components.features(site,held)
        args = (starts,cal,neural,test['counts'],corrections)
        pred,weights = compose(*args)
        # Re-evaluate without any other receiving rows, including the feature map.
        for i in range(len(held)):
            one = expand(((canonical(test['query'][i:i+1])-center)/scale).clip(-4.,4.))
            c = np.column_stack([one@quadratic,one[:,:17]@linear]).clip(-6.,6.)
            single,_ = compose(*[arg[i:i+1] for arg in args[:4]],c)
            assert np.max(abs(single-pred[i]))<1.e-10
        old = components.packet(site,'1063',held)
        history = np.column_stack([old[k] for k in HISTORY])
        np.testing.assert_array_equal(history[:,0],tangent)
        name = site+'.npz'
        with (root/name).open('xb') as f:
            np.savez(f,ids=test['ids'],names=NAMES,values=pred,history=history,center=center,scale=scale,
                     quadratic=quadratic,linear=linear,corrections=corrections,weights=weights)
        files[name] = digest(root/name)
        print(site,len(dev),len(pred),abs(corrections).mean(0),weights.mean(0),flush=True)
    write(root/'issued.json',dict(study=1071,plan=PLAN,lock=pin,parent=PARENT,files=files,
                                   names=NAMES,history=HISTORY))


if __name__=='__main__':
    issue(Path(sys.argv[1]),sys.argv[2])
