"""Additional replay and symmetric post hoc comparison of every purged method."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts.growth1087_verify import score,g,fit,v,forecast,SCORES

VERIFIED = 'ea05f1c6bcc486d1dcd8c86c3fe2009d3f8f6ed927d5b30d6377f5f166521a7f'


def rivals(x):
    first = x.argmin(1)
    result = np.broadcast_to(x.min(1,keepdims=True),x.shape).copy()
    result[np.arange(len(x)),first] = np.partition(x,1,axis=1)[:,1]
    return result


def both(groups):
    def passes(k,a,b):
        return all(r['gain']>2.e-9 and (not a or r['negative']==0) and (not b or r['ci']['0.975'][0]>0)
                   for r in (item[k] for item in groups))
    return {key:[k for k in groups[0] if passes(k,a,b)]
            for key,a,b in [('point',0,0),('omission',1,0),('lower',0,1),('passed',1,1)]}


def inspect_panel(root,rows,key,y,p,main,extra):
    name = key+'.npz'
    tag = 'experiment' if key.endswith('experiment') else 'date'
    tags,w = score.old.omissions(rows,tag)
    nd = len(tags)
    loss = abs(p-y[:,None])
    computed = np.vstack([w@loss,*(z@loss for z in score.old.draws(rows,tag,2048))])
    del w
    differs = loss[:,:4]-loss[:,[4]]
    ref = np.vstack([z@differs for z in score.old.draws(rows,tag,32768)])
    with np.load(v.checked(root/'scores'/name,main['files'][name])) as f:
        np.testing.assert_array_equal(f['omissions'],tags)
        names = f['names'].tolist()[:45]+['stack',*g.ARMS]
        archived = f['sampled']
        full = f['gains'][:,5]+archived[:,56]
    with np.load(v.checked(root/'conditional'/name,extra['files'][name])) as f:
        np.testing.assert_array_equal(f['omissions'],tags)
        values = f['sampled']
        gap = max(v.near(computed,values),v.near(ref,f['fixed_draws']),v.near(values[:,0],archived[:,56]))
        bases = np.column_stack([archived[:,:45].min(1),archived[:,:54].min(1),full])
        old = np.minimum(bases,values[:,[0]])
        combined = np.minimum(old,values[:,1:4].min(1,keepdims=True))
        margins = np.column_stack([old,combined,values[:,:4]])-values[:,[4]]
        gap = max(gap,v.near(margins,f['gains']))
        for j,k in enumerate(f['groups'].tolist()):
            item = extra['panels'][key]['groups'][k]
            assert item['negative']==int((margins[1:nd,j]<=0.).sum())
            v.near([item['gain'],item['mae']],[margins[0,j],margins[0,j]+values[0,4]])
            v.limits(item['ci'],margins[nd:,j])
            if j>=6:
                v.limits(item['fixed_ci'],ref[:,j-6])
    strict = np.column_stack([archived[:,:45],values])
    prior = archived[:,45:54]
    best = rivals(strict)
    budget = np.minimum(best,prior.min(1,keepdims=True))
    report = {}
    for i,k in enumerate(names):
        cost = strict[:,i]
        rank = int((strict[0]<cost[0]-2.e-9).sum())+1
        report[k] = dict(mae=cost[0],purged_rank=rank,six_rank=rank+int((prior[0]<cost[0]-2.e-9).sum()),
            purged=score.previous.describe(best[:,i]-cost,nd),six=score.previous.describe(budget[:,i]-cost,nd),
            previous_six=score.previous.describe(prior.min(1)-cost,nd))
    print(key,gap,flush=True)
    return dict(check_gap=gap,methods=report)


def run(root,pin):
    fit.lock(root,'audit',pin)
    main = json.loads(v.checked(root/'scores/summary.json',SCORES).read_text())
    extra = json.loads(v.checked(root/'verification.json',VERIFIED).read_text())
    assert extra['scores']==SCORES and main['issued']==g.PIN and extra['conditional']==forecast.PIN
    h,q,_ = fit.read()
    files = []
    for folder,receipt in [(root,g.PIN),(root/'conditional',forecast.PIN)]:
        manifest = json.loads(v.checked(folder/'issued.json',receipt).read_text())
        files.append(v.checked(folder/'predictions.npz',manifest['files']['predictions.npz']))
    with np.load(files[0]) as f,np.load(files[1]) as z:
        np.testing.assert_array_equal(f['ids'],q.center)
        np.testing.assert_array_equal(z['ids'],q.center)
        np.testing.assert_array_equal(f['development'],h.center)
        p = np.column_stack([f['values'][:,9],z['values']])
        limits = np.column_stack([f['values'],z['values']])
        oof = f['oof']
    reader = fit.base.release('nci_unmeasured_scored',score.old.SCORED,manifest='release.sha256')
    source,panels = {},{}
    for site in ('FF','FG'):
        rows = fit.base.roster(site,'held')
        use = h.site.eq(site)
        mask = q.site.eq(site)
        np.testing.assert_array_equal(q.center[mask],rows.center)
        val = abs(oof[use]-h.response[use].to_numpy()[:,None])
        scores = v.pair_average(val,h.pair[use])
        source[site] = dict(oof=dict(zip(fit.NAMES,scores)),
            single_rows_source=int((h.pair[use].value_counts()==1).sum()),
            single_rows_target=int((rows.pair.value_counts()==1).sum()),
            ranges=dict(zip(fit.NAMES+g.ARMS,np.column_stack([limits[mask].min(0),limits[mask].max(0)]).tolist(),strict=True)))
        with np.load(reader('held/'+site+'_outcomes.npz')) as f:
            np.testing.assert_array_equal(f['ids'],rows.center)
            y = f['values']
        line = rows.groupby('pair').line.transform('nunique').to_numpy()
        for view,j in [('date',line>0),('experiment',line>0),('single',line==1),('multiple',line>1)]:
            k = site+'_'+view
            panels[k] = inspect_panel(root,rows[j],k,y[j],p[mask][j],main,extra)
    joint = {group:both([{k:v[group] for k,v in panels[s+'_date']['methods'].items()} for s in source])
             for group in ('purged','six','previous_six')}
    fit.write(root/'audit.json',dict(study=1087,lock=pin,verified=VERIFIED,post_hoc=True,
              source=source,panels=panels,joint=joint))


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
