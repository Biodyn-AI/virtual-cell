"""944. Reuse 938 comparison arithmetic with additional controls and prior checks."""
import itertools
import json
import sys
import numpy as np
from scripts import systems_division_pilot as m
from scripts import systems_division_recalibration_score as prior
from scripts import systems_division_incidence_score as prev
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as old

OUT = m.HOME/'assessment'


def roster(names):
    b.require(len(names)==len(set(names))==276 and names[267]=='recal_distribution','Roster')
    labels = names+[a+'+'+c for a,c in itertools.combinations(names,2)]
    shared = old.OTHER | set(names[167:178]) | set(m.parent.parent.parent.NAMES[1:])
    shared |= (set(m.parent.parent.NAMES)-{'ctx_phase'}) | (set(m.parent.NAMES)-{'recal_local'})
    shared |= set(m.NAMES[:-1])-{'pilot_local'}
    local = [i for i,label in enumerate(labels) if not shared.intersection(label.split('+'))]
    groups = dict(full=slice(None),singles=slice(0,len(names)),original=slice(0,26),public=slice(24,26))
    for study,limit in zip((395,876,884,890,896,907,922,932,938),(202,208,215,221,229,237,247,256,267)):
        methods = set(names[:limit])
        members = [i for i,label in enumerate(labels) if set(label.split('+'))<=methods]
        groups['history'+str(study)] = members+([] if study==395 else [limit])
    groups['local'] = local
    b.require([len(labels),len(local),len(groups['history938'])]==[38226,24976,35779],'Missing rival')
    return labels,groups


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
    np.testing.assert_equal(current['base'],p[:,[names.index(k) for k in m.BASES]])
    names.extend(['recal_distribution',*m.NAMES[:-1]])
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
        gap = max(abs(loss[:,mapped]-previous['loss']).max(),abs(loss[:,267]-previous['candidate']).max())
        b.require(len(mapped)==35778 and gap<2.e-12,'938 loss mismatch')
        info.update(n=len(y),events=int(y.sum()),interruptions=int((lag[use]<0).sum()),units=len(units),
                    historical_max_error=gap)
        components = {}
        for name in ('full','history938','phase_anchor','rank_legacy','event_survival','cal_time',
                     'incidence','history_hazard','context_odds','recal_distribution','recal_levels',*m.NAMES[:-1]):
            winner = info['comparisons'][name]['winner']
            rival = np.mean([filtered[:,names.index(k)] for k in winner.split('+')],axis=0)
            gain = ((rival-y)**2-(nominee[use]-y)**2)/(len(units)*count[idx])
            components[name] = dict(event=gain[y].sum(),negative=gain[lag[use]==0].sum(),
                                    interrupted=gain[lag[use]<0].sum())
            if name=='history938':
                info['breakdown'] = prev.prior.diagnose(f[use],h[use],lag[use],birth[use],
                    2 if site=='Granada' else 4,nominee[use],rival)
                info['review'] = prev.utility(f[use],h[use],lag[use],names,filtered,nominee[use],rival)
        review = info['review']
        for model in ('context_odds','recal_distribution'):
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
    issued = json.loads(b.checked(m.HOME/'issued.json',release).read_text())
    b.require(issued['lock']==pin and list(issued['sites'])==list(b.SITES) and issued['study']==944,
              'Incomplete issuance')
    for site,entry in issued['sites'].items():
        b.checked(m.HOME/f'{site}.npz',entry['file'])
    OUT.mkdir()
    panels = {site:evaluate(site,issued) for site in b.SITES}
    primary = [panels[site]['all']['comparisons'] for site in list(b.SITES)[:2]]
    passed = all(min(t['full']['absolute']['99375'][0],t['full']['omission'][0],
                     t['assignment']['absolute']['975'][0])>0 for t in primary)
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in primary) for k in
              (*m.NAMES[:-1],'phase_anchor','rank_legacy','event_survival','cal_time','incidence','history_hazard','context_odds','recal_distribution','recal_levels')}
    contribution = all(checks[k] for k in ('pilot_cell','pilot_free','pilot_field','pilot_mass','recal_distribution','recal_levels'))
    files = {path.name:b.digest(path) for path in sorted(OUT.glob('*.npz'))}
    record = dict(study=944,issued=release,lock=pin,files=files,panels=panels,
                  passed=passed,component_checks=checks,joint=contribution)
    print('Scores',m.parent.parent.parent.save(OUT/'scores.json',record),flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
