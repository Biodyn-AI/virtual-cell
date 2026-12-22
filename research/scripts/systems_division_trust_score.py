"""981. Compare cell-dependent mixing with all previous measures."""
import itertools
import json
import sys
import numpy as np
from scripts import systems_division_trust as m
from scripts import systems_division_memory_assess as prior
from scripts import systems_division_incidence_score as prev
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as old
from scripts.systems_division_transitions_score import matched

OUT = m.HOME/'assessment'
OLD = []
ancestor = m.parent
for _ in range(6):
    OLD.extend(ancestor.NAMES)
    ancestor = ancestor.parent


def roster(names):
    b.require(len(names)==len(set(names))==348 and names[337]=='memory_joint','Roster')
    previous,original = prior.roster(names[:337])
    labels = names+[a+'+'+c for a,c in itertools.combinations(names,2)]
    index = {name:i for i,name in enumerate(labels)}
    groups = dict(full=slice(None),singles=slice(0,len(names)),original=slice(0,26),public=slice(24,26))
    for k,j in original.items():
        if k.startswith('history'):
            groups[k] = [index[previous[i]] for i in j]
    groups['history978'] = [index[label] for label in previous]+[337]
    local = {previous[i] for i in original['local'] if i<337}
    groups['local'] = [j for j,k in enumerate(labels) if set(k.split('+'))<=local]
    b.require([len(labels),len(groups['local']),len(groups['history978'])]==[60726,26106,56954],
              'Incomplete contest')
    return labels,groups


# As in 944, minimize within each rival group separately for every omission and draw.
def compare(names,loss,own,chance):
    labels,groups = roster(names)
    weights,mass = old.draws(len(own))
    point = loss.mean(0)
    # Store every deletion, allowing later inspection of individual recordings.
    def reduce(table):
        selected = [table[:,cols].min(1) for cols in groups.values()]
        return np.column_stack([table[:,:len(names)],*selected])
    omit = reduce((loss.sum(0)-loss)/(len(own)-1))
    omit = np.column_stack([omit,(chance.sum()-chance)/(len(own)-1)])
    omit -= ((own.sum()-own)/(len(own)-1))[:,None]
    sampled = np.empty((len(weights),len(names)+len(groups)))
    for start in range(0,len(weights),192):
        take = slice(start,start+192)
        sampled[take] = reduce(weights[take]@loss)
    sampled = np.column_stack([sampled,weights@chance])
    errors = weights@own
    comparisons = {}
    for col,name in enumerate([*names,*groups,'assignment']):
        if name=='assignment':
            winner,score = name,chance.mean()
        elif name in groups:
            possible = np.arange(len(point))[groups[name]]
            best = possible[point[possible].argmin()]
            winner,score = labels[best],point[best]
        else:
            winner,score = name,point[col]
        rival = sampled[:,col]
        zero = int(mass[rival<=0].sum())
        delta,gap = rival-errors,score-own.mean()
        comparisons[name] = dict(winner=winner,brier=score,gain=gap,pct=100*gap/score if score>0 else None,
            absolute=old.limits(delta,mass),relative=old.limits(100*delta/rival,mass) if not zero else None,
            undefined=zero,omission=[omit[:,col].min(),omit[:,col].max()])
    info = dict(comparisons=comparisons,nominee=own.mean(),draws=int(mass.sum()),rivals=len(labels),
                rank=1+int(np.count_nonzero(point<own.mean())),ties=int(np.count_nonzero(point==own.mean())))
    return labels,info,omit


def source(site,issued):
    current = b.load(b.checked(m.HOME/(site+'.npz'),issued['sites'][site]['file']))
    earlier = json.loads(m.previous('issued.json').read_text())
    f,h,lag,names,p,inc,birth = prior.source(site,earlier)
    for k,j in [('field',f),('hour',h),('birth',birth),('names',m.NAMES)]:
        np.testing.assert_array_equal(current[k],j)
    with np.load(m.previous(f'{site}.npz')) as proof:
        np.testing.assert_array_equal(current['key'],proof['key'])
    np.testing.assert_equal(current['base'],p[:,names.index('pilot_support')])
    names.extend(['memory_joint',*m.NAMES[:-1]])
    return f,h,lag,names,np.c_[p,inc,current['pred'][:,:-1]],current['pred'][:,-1],birth


def evaluate(site,issued):
    f,h,lag,names,p,nominee,birth = source(site,issued)
    summaries = {}
    for mask,use in [('all',np.ones(len(f),bool)),('resolved',lag>=0)]:
        units,idx,count = np.unique(f[use],return_inverse=True,return_counts=True)
        y = lag[use]>0
        filtered = p if mask=='all' else p[use]
        loss,own,chance = old.losses(f[use],h[use],y,filtered,[nominee[use]])
        labels,info,omit = compare(names,loss,own,chance)
        info['near_ties'] = [labels[i] for i in np.flatnonzero(abs(loss.mean(0)-own.mean())<=1.e-14)]
        previous = b.load(m.previous(f'assessment/{site}_{mask}.npz'))
        np.testing.assert_array_equal(previous['units'],units)
        lookup = {name:i for i,name in enumerate(labels)}
        mapped = [lookup[k] for k in previous['labels']]
        gap = max(abs(loss[:,mapped]-previous['loss']).max(),abs(loss[:,337]-previous['candidate']).max())
        b.require(len(mapped)==56953 and gap<2.e-12,'978 loss mismatch')
        info.update(n=len(y),events=int(y.sum()),interruptions=int((lag[use]<0).sum()),units=len(units),
                    historical_max_error=gap)
        components = {}
        for name in ('full','history978','history976','history966','history954','history949','history944','history938','phase_anchor','rank_legacy','event_survival','cal_time',
                     'incidence','history_hazard','context_odds','recal_distribution','recal_levels',*OLD,*m.NAMES[:-1]):
            winner = info['comparisons'][name]['winner']
            rival = np.mean([filtered[:,names.index(k)] for k in winner.split('+')],axis=0)
            gain = ((rival-y)**2-(nominee[use]-y)**2)/(len(units)*count[idx])
            components[name] = dict(event=gain[y].sum(),negative=gain[lag[use]==0].sum(),
                                    interrupted=gain[lag[use]<0].sum())
            budgets = {'history944':('pilot_support','previous_matched'),'history949':('jump_state','matched949'),
                       'history954':('surprise_state','matched954'),'history966':('neighborhood_field','matched966'),
                       'history976':('cardinality_joint','matched976'),'history978':('memory_joint','matched')}
            if name in budgets:
                model,tag = budgets[name]
                scores = np.c_[nominee[use],filtered[:,names.index(model)],rival]
                info[tag] = matched(idx,h[use],y,scores)
            if name=='history978':
                info['breakdown'] = prev.prior.diagnose(f[use],h[use],lag[use],birth[use],
                    2 if site=='Granada' else 4,nominee[use],rival)
                info['review'] = prev.utility(f[use],h[use],lag[use],names,filtered,nominee[use],rival)
        review = info['review']
        for model in ('context_odds','recal_distribution','pilot_support','jump_state','surprise_state','neighborhood_field','cardinality_joint','memory_joint'):
            base = filtered[:,names.index(model)]
            alerts = prev.calibration.alerts
            _,a = alerts(y,nominee[use],f[use])
            detail,c = alerts(y,base,f[use])
            draws,mass = old.draws(len(units))
            delta = a-c
            drops = (delta.sum()-delta)/(len(delta)-1)
            detail.update(gain=delta.mean(),intervals=old.limits(draws@delta,mass),
                          omission=[drops.min(),drops.max()])
            review['controls'][model] = detail
        info['components'] = components
        summaries[mask] = info
        np.savez(OUT/f'{site}_{mask}.npz',labels=labels,loss=loss,candidate=own,chance=chance,
                 units=units,omissions=omit,comparisons=list(info['comparisons']))
        print(site,mask,'rank',info['rank'],info['comparisons']['full'],flush=True)
        del filtered,previous
    return summaries


def run(pin,release):
    m.freeze(pin)
    b.checked(m.previous('assessment/scores.json'),'24c8011765b7de6d807c74b6bdad17335d78296b96ee4dc33c6191c9bc6d2b03')
    issued = json.loads(b.checked(m.HOME/'issued.json',release).read_text())
    b.require(issued['lock']==pin and list(issued['sites'])==list(b.SITES) and issued['study']==981 and issued['network']==m.parent.ISSUE,
              'Incomplete issuance')
    for site,entry in issued['sites'].items():
        b.checked(m.HOME/f'{site}.npz',entry['file'])
    OUT.mkdir()
    panels = {site:evaluate(site,issued) for site in b.SITES}
    primary = [panels[site]['all']['comparisons'] for site in list(b.SITES)[:2]]
    passed = all(min(t['full']['absolute']['99375'][0],t['full']['omission'][0],
                     t['assignment']['absolute']['975'][0])>0 for t in primary)
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in primary) for k in
              (*m.NAMES[:-1],*OLD,'phase_anchor','rank_legacy','event_survival','cal_time','incidence','history_hazard','context_odds','recal_distribution','recal_levels')}
    contribution = all(checks[k] for k in ('pilot_support','memory_joint',*m.NAMES[:4],*m.NAMES[6:8]))
    files = {path.name:b.digest(path) for path in sorted(OUT.glob('*.npz'))}
    record = dict(study=981,issued=release,lock=pin,files=files,panels=panels,
                  passed=passed,component_checks=checks,joint=contribution)
    print('Scores',m.save(OUT/'scores.json',record),flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
