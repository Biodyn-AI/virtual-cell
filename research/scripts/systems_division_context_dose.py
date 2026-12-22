"""Exploratory analysis of how strongly to apply the estimated shift."""
import json
import numpy as np
from scipy.special import expit,logit
from scripts import systems_division_context as m
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as old
from scripts import systems_division_renewal_verify as ref
from scripts import systems_division_trajectories as geometry

SCORES = 'b497afc593e42e179771d104f77ea5e176d936828d4d0356d18456a834610d65'
DOSES = np.arange(9)/4


def curve(a,z,y,units):
    _,idx,count = np.unique(units,return_inverse=True,return_counts=True)
    wt = 1/(len(count)*count[idx])
    grid,h = np.linspace(0,2,257,retstep=True)
    bound = .625*(wt@np.square(z))
    values,gradients = [],[]
    levels = []
    for i,scale in enumerate(grid):
        p = expit(a+scale*z)
        err = (p-y)**2
        values.append(wt@err)
        gradients.append(wt@(2*(p-y)*p*(1-p)*z))
        if i%32==0:
            levels.append(np.bincount(idx,weights=err)/count)
    # Independent interpolation check at the 256 interval midpoints.
    for left,right in zip(grid[:-1],grid[1:]):
        p = 1/(1+np.exp(-a-(left+right)*z*.5))
        cost = (np.bincount(idx,weights=np.square(p-y))/count).mean()
        j = round(left/h)
        assert abs(cost-(values[j]+values[j+1])*.5)<=bound*h*h/8+1.e-12
    best = int(np.argmin(values))
    note = dict(lower=values[best]-bound*h*h/8-1.e-12,upper=values[best]+1.e-12,
                lambda_grid=grid[best],second_bound=bound,loss=values,gradient=gradients,
                gradient_lower=min(gradients)-bound*h/2-1.e-12,
                gradient_upper=max(gradients)+bound*h/2+1.e-12)
    return note,np.column_stack(levels)


def paired(bank,loss):
    """Reuse an identical reselected reference for each of the nine fixed doses."""
    n = len(bank)
    schedule,mass = old.draws(n)
    rival = np.empty(len(schedule))
    for j in range(0,len(schedule),256):
        sl = slice(j,j+256)
        rival[sl] = (schedule[sl]@bank).min(1)
    estimate = bank.mean(0).min()
    omit = (bank.sum(0)-bank).min(1)/(n-1)
    undefined = int(mass[rival<=0].sum())
    comparisons = []
    for candidate in loss.T:
        delta = rival-schedule@candidate
        point = estimate-candidate.mean()
        relative = 100*delta/rival if not undefined else None
        entry = dict(estimate=candidate.mean(),rival=estimate,gain=point,
                     pct=100*point/estimate if estimate else None,
                     omissions=(omit-(candidate.sum()-candidate)/(n-1)).tolist(),
                     undefined=undefined,absolute=old.limits(delta,mass),
                     relative=None if undefined else old.limits(relative,mass))
        for key,arr in [('absolute',delta),('relative',relative)]:
            if arr is not None:
                for q,v in ref.intervals(np.repeat(arr,mass)).items():
                    np.testing.assert_allclose(v,entry[key][q],rtol=0.,atol=1.e-10)
        comparisons.append(entry)
    return comparisons


def run():
    b.require(__debug__,'Use assertions')
    scores = json.loads(b.checked(m.HOME/'assessment/scores.json',SCORES).read_text())
    issued = json.loads(b.checked(m.HOME/'issued.json',scores['issued']).read_text())
    m.freeze(scores['lock'])
    history = b.manifest(b.HOME/'SHA256SUMS',geometry.PRIOR)
    panels = {}
    for site,entry in issued['sites'].items():
        packet = b.load(b.checked(m.HOME/(site+'.npz'),entry['file']))
        file = 'assessment/'+site+'.npz'
        with np.load(b.checked(b.HOME/file,history[file])) as archives:
            np.testing.assert_equal(packet['field'],archives['field'])
            np.testing.assert_equal(packet['hour'],archives['hour'])
            lag = archives['lag']
        a = logit(np.clip(packet['pred'][:,0],1.e-8,1.-1.e-8))
        z = logit(packet['pred'][:,-1])-a
        uv = packet['offsets'][-1,entry['rows']:]
        expected = entry['retention']['context_odds']*m.shift(packet['pred'][:,0],uv)
        np.testing.assert_allclose(z,expected,rtol=0.,atol=1.e-12)
        for mask,use in [('all',np.ones(len(lag),bool)),('resolved',lag>=0)]:
            name = site+'_'+mask
            panel = scores['panels'][site][mask]
            prev = b.load(m.previous('assessment/'+name+'.npz'))
            np.testing.assert_equal(prev['units'],np.unique(packet['field'][use]))
            earlier = np.column_stack([prev['loss'],prev['candidate']])
            assert earlier.shape[1]==30629
            note,loss = curve(a[use],z[use],lag[use]>0,packet['field'][use])
            rows = dict(earlier=paired(earlier,loss),nominee922=paired(earlier[:,[-1]],loss),
                        anchor=paired(loss[:,[0]],loss))
            # At unit dose this must reproduce the archived paired assessment.
            for label,key in [('earlier','history922'),('nominee922','history_hazard'),('anchor','ctx_anchor')]:
                left,right = rows[label][4],panel['comparisons'][key]
                for metric in ('gain','pct'):
                    np.testing.assert_allclose(left[metric],right[metric],atol=1.e-10,rtol=0.)
                np.testing.assert_allclose([min(left['omissions']),max(left['omissions'])],
                                           right['omission'],atol=1.e-12,rtol=0.)
                for metric in ('absolute','relative'):
                    if right[metric] is None:
                        assert left[metric] is None
                        continue
                    for q,values in right[metric].items():
                        np.testing.assert_allclose(left[metric][q],values,atol=1.e-10,rtol=0.)
            leader = rows['earlier'][0]['rival']
            gap = loss.mean(0)-leader
            best = note['upper']-1.e-12
            note.update(base_gap=gap[0],change=gap[4]-gap[0],registered_gap=gap[4],
                        best_gap=best-leader,range_excludes_win=bool(note['lower']>leader))
            panels[name] = dict(curve=note,comparisons=rows)
            print(name,leader,loss.mean(0)[[0,4]],note['lambda_grid'],best,
                  note['gradient_lower'],note['gradient_upper'],note['range_excludes_win'],flush=True)
            del earlier,prev
    record = dict(study=932,hindsight=True,scores=SCORES,doses=DOSES.tolist(),panels=panels)
    print('Saved',m.parent.save(m.HOME/'dose_check.json',record))


if __name__=='__main__':
    run()
