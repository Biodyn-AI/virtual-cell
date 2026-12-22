"""1078 historical diagnostic. Separate assay readout, aligned correction and field leads."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import growth1078_replay as replay
from scripts import growth1078_verify as audit
from scripts.growth1078_verify import fit,score,v
from scripts.systems_growth_geometry import independent

MODELS = ['transfer','scratch','shuffled','independent','minimum','974L','aligned','aligned_scratch']
MARGINS = ['transfer_over_'+k for k in MODELS[1:5]]+['aligned_over_974L','scratch_over_974L']
PROOF = '0be422a5c78e373fc5f3e7001e4c7ab9924a21efa95aa659c36e71a333f48920'


def predict(x,offset):
    raw = 100.-25.*np.sinh(x).reshape(-1,2,3)
    base = independent(raw)[:,1,1]
    return np.column_stack([base[:,None]+15.*np.sinh(offset),base,raw[:,:,1].min(1)])


def gains(errors):
    return errors[:,[1,2,3,4,5,5]]-errors[:,[0,0,0,0,6,7]]


def joint(panels):
    roster = list(panels[0])
    assert all(list(g)==roster for g in panels)
    def includes(name,drop,interval):
        return all(r['gain']>2.e-9 and (not drop or r['negative']==0)
                   and (not interval or r['ci']['0.975'][0]>0) for r in (g[name] for g in panels))
    return {k:[name for name in roster if includes(name,d,j)]
            for k,d,j in [('point',0,0),('omissions',1,0),('lower',0,1),('both',1,1)]}


def common(summary):
    panels = [summary['panels'][s+'_date'] for s in ('FF','FG')]
    report = {}
    for key in ('prior_matched','prior'):
        rows = [dict({k:x[key] for k,x in p['screen'].items()},unexpected1078=p['groups'][key]) for p in panels]
        assert len(rows[0])==92
        report[key] = joint(rows)
    return report


def lock(root,stage_pin):
    fit.lock(root,'diagnostic',stage_pin)
    verified = json.loads(fit.checked(root/'verification.json',PROOF).read_text())
    assert verified['scores']==audit.SCORED and verified['issued']==score.ISSUED
    return json.loads(fit.checked(root/'issued.json',score.ISSUED).read_text())


def issue(root,pin):
    proof = lock(root,pin)
    folder = root/'diagnostics'
    folder.mkdir()
    nets,_ = fit.models(root)
    files = {}
    for site in ('FF','FG'):
        name = site+'.npz'
        packet = fit.records.packet(site,'held')
        x = packet['query'][:,:6]
        direct = predict(x,np.column_stack([fit.surface(nets,x,k)[:,4] for k in MODELS[:3]]))
        # Replay the neural readout and reconstruct the expectation from 1046's query offset.
        mu = 100.-25.*np.sinh(packet['query'][:,10])
        base = mu+15.*np.sinh(packet['query'][:,9])
        check = [base+15.*np.sinh(replay.law(nets,x,k)[:,4]) for k in MODELS[:3]]
        v.near(direct,np.column_stack([*check,base,100.-25.*np.sinh(x[:,[1,4]].max(1))]))
        with np.load(fit.checked(root/name,proof['files'][name])) as f:
            np.testing.assert_array_equal(packet['ids'],f['ids'])
            v.near(mu,f['reference'])
            p = np.column_stack([direct,f['reference'],f['values'][:,8:10]])
        with (folder/name).open('xb') as out:
            np.savez(out,ids=packet['ids'],values=p)
        files[name] = fit.digest(folder/name)
    fit.write(folder/'issued.json',dict(study=1078,main=PROOF,lock=pin,models=MODELS,files=files))


def panel(rows,p,y):
    err = abs(p-y[:,None])
    labels,w = score.old.omissions(rows,'date')
    nd = len(labels)
    values = np.vstack([w@err,*(z@err for z in score.old.draws(rows,'date',32768))])
    del w
    tags,weights = v.deletions(rows,'date')
    assert labels==tags
    v.near(v.pair_average(err,rows.pair),values[0])
    gap = v.near(weights@err,values[:nd])
    del weights
    margins = gains(values)
    delta = np.column_stack([err[:,1:5]-err[:,[0]],err[:,[5]]-err[:,6:]])
    ref = np.vstack([z@delta for z in v.sampling(rows,'date',32768)])
    gap = max(gap,v.near(margins[nd:],ref))
    report = {}
    for j,k in enumerate(MARGINS):
        row = score.previous.describe(margins[:,j],nd)
        v.limits(row['ci'],ref[:,j])
        report[k] = row
    return dict(mae=dict(zip(MODELS,values[0],strict=True)),margins=report,omissions=nd-1,
                sampled=len(ref),replay_gap=gap),dict(values=values,omissions=labels)


def assess(root,pin):
    folder = root/'diagnostics'
    proof = json.loads(fit.checked(folder/'issued.json',pin).read_text())
    lock(root,proof['lock'])
    assert proof['models']==MODELS and proof['main']==PROOF
    summary = json.loads(fit.checked(root/'scores/summary.json',audit.SCORED).read_text())
    joint_leads = common(summary)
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
        g = summary['panels'][site+'_date']['groups']
        for k in ('aligned','aligned_scratch'):
            v.near(report['mae'][k],g[k+'1078']['mae'])
        panels[site] = report
        path = folder/('draws_'+name)
        with path.open('xb') as out:
            np.savez_compressed(out,**arrays)
        files[path.name] = fit.digest(path)
        print(site,report['mae'],flush=True)
    fit.write(folder/'summary.json',dict(study=1078,post_hoc=True,issue=pin,main=audit.SCORED,
                                        joint=joint_leads,panels=panels,files=files))


if __name__=='__main__':
    fit.torch.set_num_threads(1)
    {'issue':issue,'score':assess}[sys.argv[1]](Path(sys.argv[2]),sys.argv[3])
