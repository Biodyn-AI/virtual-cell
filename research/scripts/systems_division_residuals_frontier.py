"""Paired post hoc contrasts for all additions to the 995 field in study 996."""
import csv
import gzip
import io
import json
from pathlib import Path
import numpy as np
from scripts import systems_division_residuals as m
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as sampling

PIN = '5c09c1ed8ccad2b5ec748bf3f9255ed044cc3e38180f90dcb9888a37e4160d44'
LEVELS = [.025,.975,.0125,.9875,.003125,.996875]
HOME = m.HOME


def split(labels,cutoff):
    """Previous singles through cutoff. Its nominee entered no previous pair."""
    eligible = set(labels[:cutoff])
    old = [i for i,k in enumerate(labels) if i==cutoff or set(k.split('+'))<=eligible]
    return np.array(old),np.setdiff1d(np.arange(len(labels)+1),old)


def bounds(matrix,mass):
    if mass.max()==1:
        return np.quantile(matrix,LEVELS,axis=0).T
    order = np.argsort(matrix,axis=0)
    cumulative = np.cumsum(mass[order],axis=0)
    sorted_values = np.take_along_axis(matrix,order,axis=0)
    cols = np.arange(matrix.shape[1])
    out = []
    for q in LEVELS:
        pos = (mass.sum()-1)*q
        x,y = [sorted_values[(cumulative<=j).sum(0),cols] for j in (np.floor(pos),np.ceil(pos))]
        out.append(x+(pos-np.floor(pos))*(y-x))
    return np.stack(out,axis=1)


def panel(name,receipt,previous,controls,writer):
    z = b.load(b.checked(HOME/'assessment'/name,receipt['files'][name]))
    labels = z['labels'].tolist()
    old,new = split(labels,labels.index('environment_joint'))
    labels.append('residuals_joint')
    assert len(old)==78211 and len(new)==4411
    names = [labels[i] for i in new]
    units = z['units']
    n = len(units)
    extra = np.column_stack((z['loss'][:,new[:-1]],z['candidate']))
    archive = b.load(b.checked(m.parent.HOME/'assessment'/name,previous['files'][name]))
    np.testing.assert_equal(archive['units'],z['units'])
    np.testing.assert_equal(np.array(labels)[old[old!=395]],archive['labels'])
    np.testing.assert_allclose(z['loss'][:,old[old!=395]],archive['loss'],atol=2.e-12,rtol=0.)
    np.testing.assert_allclose(z['loss'][:,395],archive['candidate'],atol=2.e-12,rtol=0.)
    field = z['loss'][:,old]
    del z
    w,mass = sampling.draws(n)
    weights = np.vstack((np.full(n,1/n),(1.-np.eye(n))/(n-1),w))
    best = np.hstack([(weights[i:i+192]@field).min(1) for i in range(0,len(weights),192)])
    selected = np.r_[np.arange(n+1),np.linspace(n+1,len(best)-1,7,dtype=int)]
    direct = np.minimum((archive['loss'].T@weights[selected].T).min(0),weights[selected]@archive['candidate'])
    np.testing.assert_allclose(best[selected],direct,rtol=0.,atol=2.e-12)
    del field,archive
    projected = weights@extra
    offset = 1+n
    tests = [names.index(k) for k in controls]+[len(names)-1]
    result = {}
    saved_rows = []
    def report(keys,candidates,leaders,target):
        delta = leaders-candidates
        skip = (leaders[offset:]<=0).any(0)
        relative = 100*delta/np.where(leaders>0,leaders,1.)
        absolute = bounds(delta[offset:],mass)
        ratio = bounds(relative[offset:],mass)
        for i,k in enumerate(keys):
            unit = i if leaders.shape[1]>1 else 0
            if skip[unit]:
                ratio[i] = np.nan
            omissions = delta[1:offset,i]
            row = [name[:-4],target,k,candidates[0,i],leaders[0,unit],delta[0,i],relative[0,i],
                   omissions.min(),omissions.max(),*absolute[i],*ratio[i]]
            writer.writerow(row)
            if k in controls or k in ('residuals_joint','per_draw_best'):
                saved_rows.append((target+':'+k,omissions))
                if n<=7:
                    expanded = np.repeat(delta[offset:,i],mass)
                    np.testing.assert_allclose(np.quantile(expanded,LEVELS),absolute[i],rtol=0.,atol=1.e-13)
                result[target+':'+k] = dict(gain=delta[0,i],percent=relative[0,i],
                    lower_omission=omissions.min(),absolute=absolute[i].tolist(),
                    relative=None if skip[unit] else ratio[i].tolist())
        return int((delta[0]>0).sum()),int((absolute[:,4]>0).sum()),int((delta[1:offset].min(0)>0).sum())
    counts = np.zeros(3,int)
    for i in range(0,len(names),128):
        counts += report(names[i:i+128],projected[:,i:i+128],best[:,None],'previous')
    floor = projected.min(1)
    report(['per_draw_best'],floor[:,None],best[:,None],'optimistic')
    # The second minimum handles a winning entry's self-exclusion, including ties.
    second = np.partition(projected,1,axis=1)[:,1]
    subset = projected[:,tests]
    rivals = np.minimum(best[:,None],np.where(subset==floor[:,None],second[:,None],floor[:,None]))
    report([names[i] for i in tests],subset,rivals,'current')
    path = HOME/('frontier_'+name)
    with path.open('xb') as stream:
        np.savez(stream,names=names,units=units,
                 all_omissions=best[1:offset,None]-projected[1:offset],keys=[k for k,_ in saved_rows],
                 controls=np.stack([row for _,row in saved_rows],axis=1))
    print(name,counts,flush=True)
    return dict(counts=counts.tolist(),contrasts=result,omissions=b.digest(path)),set(np.asarray(names)[projected[0]<best[0]])


def run():
    assert __debug__
    receipt = json.loads(b.checked(HOME/'assessment/scores.json',PIN).read_bytes())
    previous = json.loads(b.checked(m.parent.HOME/'assessment/scores.json',m.SCORES).read_bytes())
    winners = set('residuals_early+residuals_'+k for k in ('reverse','late','omit'))
    winners.update(k+'+residuals_early' for k in ('environment_anchor','residuals_pooled','residuals_cell',
                                                 'residuals_level','residuals_rotate','residuals_together'))
    headers = ['panel','against','forecast','loss','rival_loss','gain','percent','min_omission','max_omission']
    fields = ['lo95','hi95','lo975','hi975','lo99375','hi99375']
    path = HOME/'frontier.csv.gz'
    results,sets = {},{}
    with path.open('xb') as out, gzip.GzipFile(filename='',fileobj=out,mode='wb',mtime=0) as zipped:
        with io.TextIOWrapper(zipped,encoding='utf-8',newline='') as stream:
            writer = csv.writer(stream,lineterminator='\n')
            writer.writerow(headers+fields+['pct_'+key for key in fields])
            for site in b.SITES:
                for mask in ['all','resolved']:
                    name = f'{site}_{mask}'
                    results[name],sets[name] = panel(name+'.npz',receipt,previous,sorted(winners),writer)
    assert sets['Clemson20_all']&sets['Granada_all']==winners
    info = dict(study=996,scores=PIN,previous=m.SCORES,panels=results,rows=b.digest(path),shared=sorted(winners),
                plan=b.digest(Path('docs/systems_division_residuals_frontier_plan.md')))
    print('Follow-up',m.save(HOME/'frontier.json',info))


if __name__=='__main__':
    run()
