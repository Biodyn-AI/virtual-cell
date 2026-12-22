"""Separate sensitivity to recorded departures from the effect of availability flags."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from scripts import growth1046 as graph
from scripts import growth1057 as common

PLAN = '281ad2001f7b3c6ae9e853ad527724819b75f2ee9640865258077eaab398433d'
PARENT = 'e50fe23efca806a95abfadf70457c139c13e648052da9b18756bf0c268a72737'
NAMES = [k+'1063' for k in ('flags','values','odd','neutral','twice','uniform','nonlinear',
                             'attenuate','common','tangent')]
HISTORY = ['uniform1057','unshrunk1052','start1046']
digest,write = graph.base.digest,common.write


def lock(root,kind,pin):
    if not __debug__:
        raise RuntimeError('Assertions required')
    assert digest(Path('docs/growth1063_plan.md'))==PLAN
    manifest = root/(kind+'.sha256')
    assert digest(manifest)==pin
    for line in manifest.read_text().splitlines():
        h,name = line.split('  ',1)
        assert digest(Path(name))==digest(root/'repo'/name)==h


def source(folder,pin,name):
    path = folder/'issued'
    assert digest(path/'issued.json')==pin
    assert digest(path/name)==json.loads((path/'issued.json').read_text())['files'][name]
    with np.load(path/name) as f:
        return {k:f[k] for k in f.files}


def response(models,q,t,ok):
    """The sum gives one exact derivative per query because no layers mix rows."""
    values,gradients = [],[]
    for amount in (-1.,0.,1.,1.5):
        scale = torch.full((len(q),),amount,dtype=q.dtype,requires_grad=amount in (0.,1.))
        scaled = torch.cat([t[...,:6],t[...,6:]*scale[:,None,None,None]],dim=-1)
        pred = sum(model(q,scaled,ok,'full') for model in models)*(10./len(models))
        values.append(pred.detach().numpy())
        if scale.requires_grad:
            gradients.append(torch.autograd.grad(pred.sum(),scale)[0].numpy())
    return np.column_stack(values+gradients)


def compose(a,h,c,signal):
    neg,zero,full,more,left,right = signal.T
    u = a+(full-h)
    return np.column_stack([a+(zero-h),a+(full-zero),a+.5*(full-neg),u+.5*left,u+right,
                            a+1.5*(full-h),a+(more-h),u-.5*right,c+.5*right,u+.5*right])


def issue(root,pin):
    lock(root,'issue',pin)
    models = []
    for seed in graph.SEEDS:
        state = source(graph.OUT,common.prev.PRIOR,f'weights{seed}.npz')
        model = graph.Attention().double().eval().requires_grad_(False)
        model.load_state_dict({k:torch.from_numpy(state[k]) for k in model.state_dict()})
        models.append(model)
    files = {}
    for site in ('FF','FG'):
        name = site+'.npz'
        packet = common.prev.packet(site,'held')
        older = source(common.OUT,PARENT,name)
        np.testing.assert_array_equal(packet['ids'],older['ids'])
        assert older['names'].tolist()==common.NAMES and packet['names'].tolist()==graph.NAMES
        query = torch.from_numpy(packet['query'])
        donor = torch.from_numpy(packet['donor'])
        batches = []
        for j in range(0,len(query),192):
            ix = slice(j,j+192)
            edges = torch.from_numpy(packet['indices'][ix].astype('int64'))
            batches.append(response(models,query[ix],donor[edges],edges>=0))
        signal = np.vstack(batches)
        np.testing.assert_allclose(signal[:,2],packet['raw'][:,-1],atol=2.e-11,rtol=0.)
        a,h,c = packet['values'][:,0],packet['raw'][:,0],older['values'][:,-1]
        previous = older['history'][:,1]
        np.testing.assert_allclose(a+signal[:,2]-h,previous,atol=2.e-11,rtol=0.)
        p = compose(a,h,c,signal)
        assert np.isfinite(p).all()
        with (root/name).open('xb') as f:
            np.savez(f,ids=packet['ids'],values=p,signal=signal,names=NAMES,history=np.column_stack([c,previous,a]))
        files[name] = digest(root/name)
        print(site,len(p),'mean derivative magnitude',abs(signal[:,-1]).mean(),flush=True)
    write(root/'issued.json',dict(study=1063,plan=PLAN,lock=pin,parent=PARENT,graph=common.prev.PRIOR,
                                   files=files,names=NAMES,history=HISTORY))


if __name__=='__main__':
    torch.set_num_threads(1)
    issue(Path(sys.argv[1]),sys.argv[2])
