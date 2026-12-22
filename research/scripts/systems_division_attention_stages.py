"""Trace study 994's change in Brier error through each integration step."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.special import expit
from scripts import systems_division_attention as m
from scripts import systems_division_population as pop
from scripts import systems_division_population_partition as archive
from scripts import systems_division_trajectories as trajectories
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as sampling
from scripts import systems_division_transitions as steps
from scripts.systems_division_memory import store_npz




def components(f,y,a,joint,other):
    _,index,size = np.unique(f,return_inverse=True,return_counts=True)
    def average(values):
        return np.bincount(index,weights=values)/size
    base = average((a-y)**2)
    first,second = average((joint-y)**2),average((other-y)**2)
    gain = second-first
    alignment = average(2*(y-a)*(joint-other))
    proximity = average((other-a)**2)-average((joint-a)**2)
    np.testing.assert_allclose(gain,alignment+proximity,rtol=0.,atol=2.e-14)
    return dict(joint=first,other=second,joint_vs_phase=base-first,other_vs_phase=base-second,
                gain=gain,alignment=alignment,proximity=proximity,separation=average((joint-other)**2))


def replay(site,issued,packet):
    file = site+'.npz'
    old = b.load(b.checked(pop.HOME/file,issued['files'][file]))
    cache = site+'_network.npz'
    nets = b.load(b.checked(pop.HOME/cache,issued['files'][cache]))
    phase,raw,f,h,y,start = pop.old.parent.inputs(site)
    n = len(y)
    x,_,lag,_,key = b.inputs(site)
    lag = lag[x[:len(lag),0]>=24]
    np.testing.assert_equal(lag>0,y)
    for k,j in [('field',f),('hour',h),('key',nets['key'])]:
        np.testing.assert_equal(nets[k],j)
        for bank in (packet,old,start):
            np.testing.assert_equal(bank[k],j[n:])
    np.testing.assert_equal(packet['key'],key)
    def get(bank,k):
        return bank['pred'][:,bank['names'].tolist().index(k)]
    duel = b.load(pop.prior.previous(file))
    np.testing.assert_equal(duel['key'],key)
    individual = get(duel,'duel_rows')
    forecasts = {}
    base = start['pred'][:,-1]
    models = issued['sites'][site]['models']
    def conditional(name,terms):
        value,fit = steps.corrections(raw,lag,f,terms)
        assert fit==models[name]
        return steps.observed(value)
    zero = conditional('base',None)
    def close(a,c):
        np.testing.assert_allclose(a,c,rtol=0.,atol=2.e-12)
    for mode,prob in zip(('joint','alone'),nets['prob'][:2],strict=True):
        avg = prob.mean(axis=0,dtype=float)
        calibrated = conditional(mode,pop.old.features(avg)[:,:2])
        single = expit(steps.odds(base)+steps.odds(calibrated)-steps.odds(zero))
        blend = expit((steps.odds(single)+steps.odds(individual))/2)
        direct = avg[n:,2:].sum(1)
        close(get(old,'population_raw' if mode=='joint' else 'population_raw_alone'),direct)
        close(get(old,'population_'+mode),blend)
        if mode=='joint':
            close(get(old,'population_single'),single)
        for k,r in zip(('raw','calibrated','single','blend','attention'),
                       (direct,calibrated,single,blend,get(packet,'attention_'+mode)),strict=True):
            forecasts.setdefault(k,[]).append(r)
    rel = 'assessment/'+file
    stamp = b.manifest(b.HOME/'SHA256SUMS',trajectories.PRIOR)[rel]
    with np.load(b.checked(b.HOME/rel,stamp)) as saved:
        np.testing.assert_equal(saved['field'],f[n:])
        np.testing.assert_equal(saved['hour'],h[n:])
        return phase[n:],saved['lag'],forecasts


def summarize(v,weights,mass):
    omits = (v.sum()-v)/(len(v)-1)
    return dict(mean=v.mean(),intervals=sampling.limits(weights@v,mass),omissions=omits.tolist())


def run(pin):
    assert __debug__
    for rel,value in b.manifest(m.HOME/'stages.sha256',pin).items():
        b.checked(m.HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    old = json.loads(b.checked(pop.HOME/'assessment/scores.json',archive.PIN).read_text())
    issued = json.loads(b.checked(pop.HOME/'issued.json',old['issued']).read_text())
    score = json.loads(b.checked(m.HOME/'assessment/scores.json','3d6bf7bb0c13dc0c044702d43e7db3b50bb78c4d44a8f33155c94f0e625d4100').read_text())
    fresh = json.loads(b.checked(m.HOME/'issued.json',score['issued']).read_text())
    files,panels = {},{}
    for site in b.SITES:
        bank = b.load(b.checked(m.HOME/(site+'.npz'),fresh['sites'][site]['file']))
        phase,lag,forecasts = replay(site,issued,bank)
        name = 'stages_'+site+'.npz'
        files[name] = store_npz(m.HOME/name,phase=phase,field=bank['field'],hour=bank['hour'],
                                **{k:np.column_stack(v) for k,v in forecasts.items()})
        group = panels[site] = {}
        for tag,mask in [('all',np.ones(len(lag),bool)),('resolved',lag>=0)]:
            f = bank['field'][mask]
            w,mass = sampling.draws(len(np.unique(f)))
            rows = group[tag] = {}
            prior = None
            previous = old['panels'][site][tag]
            current = score['panels'][site][tag]
            def losses(key,report):
                return report['comparisons'][key]['brier']
            limits = dict(raw=(losses('population_raw',previous),losses('population_raw_alone',previous)),
                          blend=(previous['nominee'],losses('population_alone',previous)),
                          attention=(current['nominee'],losses('attention_alone',current)))
            np.testing.assert_allclose(losses('phase_anchor',current),
                np.mean([np.mean((phase[mask][f==i]-(lag[mask][f==i]>0))**2) for i in np.unique(f)]),atol=1.e-12,rtol=0.)
            for label,(first,second) in forecasts.items():
                values = components(f,lag[mask]>0,phase[mask],first[mask],second[mask])
                if label in limits:
                    np.testing.assert_allclose([values[k].mean() for k in ('joint','other')],
                                               limits[label],atol=1.e-12,rtol=0.)
                if prior is not None and label!='attention':
                    values['change'] = values['gain']-prior
                prior = values['gain']
                rows[label] = {k:summarize(v,w,mass) for k,v in values.items()}
            print(site,tag,[round(v['gain']['mean']*1.e6,2) for v in rows.values()],flush=True)
    note = dict(earlier=archive.PIN,score='3d6bf7bb0c13dc0c044702d43e7db3b50bb78c4d44a8f33155c94f0e625d4100',files=files,lock=pin,panels=panels)
    print('Saved',m.save(m.HOME/'stages.json',note))


if __name__=='__main__':
    run(sys.argv[1])
