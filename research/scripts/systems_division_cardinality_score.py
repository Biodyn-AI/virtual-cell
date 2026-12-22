"""976. Compare joint count predictions and individual probabilities with study 966."""
import itertools
import json
import sys
import numpy as np
from scripts import systems_division_cardinality as m
from scripts import systems_division_neighborhood_score as prior
from scripts import systems_division_incidence_score as prev
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as old
from scripts.systems_division_transitions_score import matched

OUT = m.HOME/'assessment'


def roster(names):
    b.require(len(names)==len(set(names))==324 and names[311]=='neighborhood_field','Roster')
    previous,original = prior.roster(names[:311])
    labels = names+[a+'+'+c for a,c in itertools.combinations(names,2)]
    index = {name:i for i,name in enumerate(labels)}
    groups = dict(full=slice(None),singles=slice(0,len(names)),original=slice(0,26),public=slice(24,26))
    for k,j in original.items():
        if k.startswith('history'):
            groups[k] = [index[previous[i]] for i in j]
    groups['history966'] = [index[label] for label in previous]+[311]
    local = {previous[i] for i in original['local'] if i<311} | {'cardinality_direct','cardinality_independent'}
    groups['local'] = [j for j,k in enumerate(labels) if set(k.split('+'))<=local]
    b.require([len(labels),len(groups['local']),len(groups['history966'])]==[52650,26106,48517],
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
    names.extend(['neighborhood_field',*m.NAMES[:-1]])
    return f,h,lag,names,np.c_[p,inc,current['pred'][:,:-1]],current['pred'][:,-1],birth


def count_score(f,h,y,counts):
    rows = m.images(f,h)
    fields = np.array([f[ix[0]] for ix in rows])
    observed = [min(3,y[ix].sum()) for ix in rows]
    selected = counts[:,np.arange(len(rows)),observed]
    b.require(selected.min()>0 and selected.max()<=1,'Count probability')
    errors = -np.log(selected)
    panel = np.stack([errors[:,fields==k].mean(axis=1) for k in np.unique(fields)])
    gain = panel[:,0]-panel[:,1]
    draws,mass = old.draws(len(panel))
    return dict(images=len(rows),independent=panel[:,0].mean(),joint=panel[:,1].mean(),
                gain=gain.mean(),omissions=((gain.sum()-gain)/(len(gain)-1)).tolist(),
                intervals=old.limits(draws@gain,mass))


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
        gap = max(abs(loss[:,mapped]-previous['loss']).max(),abs(loss[:,311]-previous['candidate']).max())
        b.require(len(mapped)==48516 and gap<2.e-12,'966 loss mismatch')
        info.update(n=len(y),events=int(y.sum()),interruptions=int((lag[use]<0).sum()),units=len(units),
                    historical_max_error=gap)
        components = {}
        for name in ('full','history966','history954','history949','history944','history938','phase_anchor','rank_legacy','event_survival','cal_time',
                     'incidence','history_hazard','context_odds','recal_distribution','recal_levels',*m.parent.parent.parent.parent.NAMES,*m.parent.parent.parent.NAMES,*m.parent.parent.NAMES,*m.parent.NAMES,*m.NAMES[:-1]):
            winner = info['comparisons'][name]['winner']
            rival = np.mean([filtered[:,names.index(k)] for k in winner.split('+')],axis=0)
            gain = ((rival-y)**2-(nominee[use]-y)**2)/(len(units)*count[idx])
            components[name] = dict(event=gain[y].sum(),negative=gain[lag[use]==0].sum(),
                                    interrupted=gain[lag[use]<0].sum())
            if name=='history944':
                scores = np.c_[nominee[use],filtered[:,names.index('pilot_support')],rival]
                info['previous_matched'] = matched(idx,h[use],y,scores)
            if name=='history949':
                scores = np.c_[nominee[use],filtered[:,names.index('jump_state')],rival]
                info['matched949'] = matched(idx,h[use],y,scores)
            if name=='history954':
                scores = np.c_[nominee[use],filtered[:,names.index('surprise_state')],rival]
                info['matched954'] = matched(idx,h[use],y,scores)
            if name=='history966':
                scores = np.c_[nominee[use],filtered[:,names.index('neighborhood_field')],rival]
                info['matched'] = matched(idx,h[use],y,scores)
                info['breakdown'] = prev.prior.diagnose(f[use],h[use],lag[use],birth[use],
                    2 if site=='Granada' else 4,nominee[use],rival)
                info['review'] = prev.utility(f[use],h[use],lag[use],names,filtered,nominee[use],rival)
        review = info['review']
        for model in ('context_odds','recal_distribution','pilot_support','jump_state','surprise_state','neighborhood_field'):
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
    with np.load(m.HOME/(site+'.npz')) as file:
        summaries['all']['cardinality'] = count_score(f,h,lag>0,file['counts'])
    return summaries


def run(pin,release):
    m.freeze(pin)
    issued = json.loads(b.checked(m.HOME/'issued.json',release).read_text())
    b.require(issued['lock']==pin and list(issued['sites'])==list(b.SITES) and issued['study']==976,
              'Incomplete issuance')
    for site,entry in issued['sites'].items():
        b.checked(m.HOME/f'{site}.npz',entry['file'])
    OUT.mkdir()
    panels = {site:evaluate(site,issued) for site in b.SITES}
    primary = [panels[site]['all']['comparisons'] for site in list(b.SITES)[:2]]
    passed = all(min(t['full']['absolute']['99375'][0],t['full']['omission'][0],
                     t['assignment']['absolute']['975'][0])>0 for t in primary)
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in primary) for k in
              (*m.NAMES[:-1],*m.parent.parent.parent.parent.NAMES,*m.parent.parent.parent.NAMES,*m.parent.parent.NAMES,*m.parent.NAMES,'phase_anchor','rank_legacy','event_survival','cal_time','incidence','history_hazard','context_odds','recal_distribution','recal_levels')}
    contribution = all(checks[k] for k in ('pilot_support','jump_state','surprise_state','neighborhood_field',*m.NAMES[2:6],*m.NAMES[8:10]))
    files = {path.name:b.digest(path) for path in sorted(OUT.glob('*.npz'))}
    record = dict(study=976,issued=release,lock=pin,files=files,panels=panels,
                  passed=passed,component_checks=checks,joint=contribution)
    print('Scores',m.save(OUT/'scores.json',record),flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
