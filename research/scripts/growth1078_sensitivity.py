"""1078. Audit the exact zero-expected comparison and two symmetric tail controls."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import growth1078_diagnostic as d
from scripts.growth1078_diagnostic import fit,score,v

PREVIOUS = 'a65e17a479785161adced8db75ec254957293db533b68f7c8d4a68f0949b3b21'
ARMS = d.MODELS[:3]
NAMES = ['nominee','exact_zero']+[k+'_'+a for k in ('raw','output','input') for a in ARMS]
MARGINS = ['nominee_over_exact_zero']+[k+'_transfer_over_'+a for k in ('output','input') for a in ARMS[1:]]
MARGINS += [k+'_over_raw_'+a for k in ('output','input') for a in ARMS]


def exact(u,h):
    return u+.5*(h[:,2]-u)+.75*(h[:,3]-u)


def limits(blocks):
    pooled = np.concatenate(blocks).reshape(-1,3)
    return np.tile(np.percentile(pooled,[.5,99.5],axis=0),(1,2))


def gain(loss):
    return loss[:,[1,6,7,9,10,2,3,4,2,3,4]]-loss[:,[0,5,5,8,8,5,6,7,8,9,10]]


def issue(root,pin):
    fit.lock(root,'sensitivity',pin)
    folder = root/'sensitivity'
    folder.mkdir()
    prior = json.loads(fit.checked(root/'diagnostics/summary.json',PREVIOUS).read_text())
    first = json.loads(fit.checked(root/'diagnostics/issued.json',prior['issue']).read_text())
    proof = d.lock(root,first['lock'])
    nets,attention = fit.models(root)
    bounds = limits([fit.records.packet(k,'development')['donor'][:,:6] for k in ('FF','FG')])
    files = {}
    for site in ('FF','FG'):
        name = site+'.npz'
        packet = fit.records.packet(site,'held')
        with np.load(fit.checked(root/name,proof['files'][name])) as f:
            np.testing.assert_array_equal(packet['ids'],f['ids'])
            nominee = f['values'][:,-1]
        with np.load(fit.checked(root/'diagnostics'/name,first['files'][name])) as f:
            np.testing.assert_array_equal(packet['ids'],f['ids'])
            raw = f['values'][:,:3]
        u,_,history,_ = fit.earlier(site,packet['ids'])
        zero = exact(u,history)
        slopes = fit.paths(packet,attention,np.zeros_like(packet['donor'][:,6:]))
        v.near(zero,u+.25*slopes[:,2]+.75*slopes[:,3])
        x = packet['query'][:,:6].clip(*bounds)
        clipped = d.predict(x,np.column_stack([fit.surface(nets,x,k)[:,4] for k in ARMS]))[:,:3]
        a,b = (100.-25.*np.sinh(x[:,[1,4]])).T
        base = np.where(np.minimum(a,b)<0,np.minimum(a,b),np.minimum(a,100.)*np.minimum(b,100.)/100.)
        v.near(clipped,np.column_stack([base+15.*np.sinh(d.replay.law(nets,x,k)[:,4]) for k in ARMS]))
        values = np.column_stack([nominee,zero,raw,raw.clip(-100,200),clipped])
        with (folder/name).open('xb') as f:
            np.savez(f,ids=packet['ids'],values=values)
        files[name] = fit.digest(folder/name)
    fit.write(folder/'issued.json',dict(study=1078,diagnostic=PREVIOUS,lock=pin,names=NAMES,
                                         files=files,bounds=bounds.tolist()))


def panel(rows,p,y):
    err = abs(p-y[:,None])
    tags,w = score.old.omissions(rows,'date')
    nd = len(tags)
    values = np.vstack([w@err,*(z@err for z in score.old.draws(rows,'date',32768))])
    del w
    labels,weights = v.deletions(rows,'date')
    assert labels==tags
    lag = v.near(weights@err,values[:nd])
    del weights
    margins = gain(values)
    delta = np.column_stack([err[:,1]-err[:,0],err[:,6:8]-err[:,[5]],err[:,9:]-err[:,[8]],
                             err[:,2:5]-err[:,5:8],err[:,2:5]-err[:,8:]])
    ref = np.vstack([z@delta for z in v.sampling(rows,'date',32768)])
    lag = max(lag,v.near(margins[nd:],ref))
    report = {}
    for j,k in enumerate(MARGINS):
        row = score.previous.describe(margins[:,j],nd)
        v.limits(row['ci'],ref[:,j])
        report[k] = row
    summary = dict(mae=dict(zip(NAMES,values[0],strict=True)),margins=report,omissions=nd-1,
                   limits=dict(zip(NAMES,np.column_stack([p.min(0),p.max(0)]).tolist(),strict=True)),
                   changed_output=(p[:,2:5]!=p[:,5:8]).sum(0).tolist(),
                   sampled=len(ref),replay_gap=lag)
    return summary,dict(values=values,omissions=tags)


def assess(root,pin):
    folder = root/'sensitivity'
    proof = json.loads(fit.checked(folder/'issued.json',pin).read_text())
    fit.lock(root,'sensitivity',proof['lock'])
    assert proof['names']==NAMES and proof['diagnostic']==PREVIOUS
    scores = json.loads(fit.checked(root/'scores/summary.json',d.audit.SCORED).read_text())
    prior = json.loads(fit.checked(root/'diagnostics/summary.json',PREVIOUS).read_text())
    panels,files = {},{}
    for site in ('FF','FG'):
        name = site+'.npz'
        rows = score.base.roster(site,'held')
        with np.load(fit.checked(folder/name,proof['files'][name])) as f:
            np.testing.assert_array_equal(rows.center,f['ids'])
            p = f['values']
        with np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as f:
            np.testing.assert_array_equal(rows.center,f['ids'])
            report,arrays = panel(rows,p,f['values'])
        v.near(report['mae']['nominee'],scores['panels'][site+'_date']['mae'])
        for k in ARMS:
            v.near(report['mae']['raw_'+k],prior['panels'][site]['mae'][k])
        panels[site] = report
        path = folder/('draws_'+name)
        with path.open('xb') as out:
            np.savez_compressed(out,**arrays)
        files[path.name] = fit.digest(path)
        print(site,report['mae'],flush=True)
    fit.write(folder/'summary.json',dict(study=1078,post_hoc=True,issue=pin,main=d.audit.SCORED,
                                        panels=panels,files=files))


if __name__=='__main__':
    fit.torch.set_num_threads(1)
    {'issue':issue,'score':assess}[sys.argv[1]](Path(sys.argv[2]),sys.argv[3])
