"""1012 supplement. Account for absolute-error changes under fixed historical comparisons."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scripts import systems_growth_gradients_verify as audit

v,OUT = audit.v,audit.OUT
PLAN = '4e95536ef7095d15703fa0a614254edfe5599f3fabbd5a65730e60c79185fc55'
ISSUE = '090e2811f9a19d5e5726e1e10067e36be1ccce98c46bc6fb452d84bcec0605c4'
COLUMNS = ['movement','toward','away','overshoot_cost','right_direction','improves','oracle','gain']
METHODS = ['copula998','node1012','no_steps1012']


def effects(a,b,y):
    movement = abs(b-a)
    before,after = abs(y-a),abs(y-b)
    correct = (b-a)*(y-a)>0.
    toward = movement*correct
    away = movement*(~correct)
    cost = 2.*(toward-before).clip(min=0.)
    oracle = abs(y-a)-abs(y-np.clip(y,np.minimum(a,b),np.maximum(a,b)))
    v.near(oracle,toward-cost/2.)
    v.near(movement,toward+away)
    v.near(before-after,toward-away-cost)
    return np.column_stack([movement,toward,away,cost,correct,after<before,oracle,before-after])


def review_panel(key,rows,delta,high,score):
    third = 'experiment' if key.endswith('experiment') else 'date'
    tags,w = v.deletions(rows,third)
    om = (w@delta).reshape(len(w),3,-1)
    draws = np.vstack([u@delta for u in v.sampling(rows,third,32768)]).reshape(-1,3,len(COLUMNS))
    np.savez(OUT/'movement'/(key+'.npz'),omissions=tags,deleted=om,sample=draws,columns=COLUMNS,heads=METHODS)
    assert len(draws)==score['fixed_draws']
    point = v.pair_average(delta,rows.pair).reshape(3,-1)
    v.near(point,om[0])
    parts = [(w[0]*mask)@delta for mask in (~high,high)]
    v.near(np.sum(parts,axis=0),point.ravel())
    output = {}
    for j,k in enumerate(METHODS):
        expected = score['groups'][k]
        v.near([expected['gain'],expected['worst_deletion']],[point[j,-1],om[1:,j,-1].min()])
        v.limits(expected['fixed_ci'],draws[:,j,-1])
        def fields(z):
            return dict(zip(COLUMNS,z.tolist(),strict=True))
        gap = expected['mae']-score['groups']['previous']['mae']
        output[k] = dict(deficit=gap,magnitude_limit=point[j,0]-gap,oracle_limit=point[j,-2]-gap,
                         avg=fields(point[j]),ordinary=fields(parts[0].reshape(3,-1)[j]),
                         high=fields(parts[1].reshape(3,-1)[j]),
                         interval=fields(np.quantile(draws[:,j],[.0125,.9875],axis=0).T),
                         omissions=fields(np.stack([om[1:,j].min(0),om[1:,j].max(0)],1)))
    return output


def load(path,pin):
    return json.loads(v.checked(path,pin).read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(score_pin):
    v.checked(Path('docs/systems_growth_gradients_movement.md'),PLAN)
    scores = load(OUT/'scores/summary.json',score_pin)
    assert scores['issued']==ISSUE and scores['previous']==audit.PRIOR
    current = load(OUT/'issued/issued.json',ISSUE)
    assert current['parent']==audit.ISSUED
    chain = current
    for root in (audit.pre.OUT,audit.pre.pre.OUT,audit.pre.pre.pre.OUT):
        chain = load(root/'issued/issued.json',chain['parent'])
    dest = OUT/'movement'
    dest.mkdir()
    panels = {}
    for site in ('FF','FG'):
        file = site+'.npz'
        rows = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        with np.load(v.checked(root/'issued'/file,chain['files'][file])) as old, \
             np.load(v.checked(OUT/'issued'/file,current['files'][file])) as new, \
             np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as target:
            for z in (old,new,target):
                np.testing.assert_array_equal(rows.center,z['ids'])
            assert old['names'][-1]=='copula998' and new['names'].tolist()==audit.NAMES
            y = target['values']
            p = new['values']
            high = new['high']>110.
            delta = np.column_stack([effects(a,p[:,-1],y) for a in [old['values'][:,-1],p[:,0],p[:,-2]]])
        single = rows.groupby('pair').line.transform('nunique').to_numpy()==1
        for view in ('date','experiment','single','multiple'):
            key = site+'_'+view
            keep = {'single':single,'multiple':~single}.get(view,np.ones(len(y),bool))
            panels[key] = review_panel(key,rows[keep],delta[keep],high[keep],scores['panels'][key])
            print(key,panels[key]['copula998']['avg'],flush=True)
    records = {k+'.npz':digest(dest/(k+'.npz')) for k in panels}
    file = OUT/'movement.json'
    with file.open('x') as out:
        json.dump(dict(study=1012,plan=PLAN,code=digest(Path(__file__)),issued=ISSUE,
                  scores=score_pin,panels=panels,files=records),out,indent=2,allow_nan=False)
        out.write('\n')
    print(digest(file))


if __name__=='__main__':
    run(*sys.argv[1:])
