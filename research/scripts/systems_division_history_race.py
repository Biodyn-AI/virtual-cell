"""Exploratory check of the selected Granada pair against all 907 estimates."""
import json
import numpy as np
from scripts import systems_division_history as m
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as old
from scripts import systems_division_renewal_verify as ref

SCORES = '4f02fb6edd5a96a5265b336a47932cd03a5bb50bcbe834244f6d1de73076b0ea'
PAIR = 'blend_boost+hist_race'


def compare(bank,paired,names):
    n = len(bank)
    choice = int(bank.mean(0).argmin())
    refscore = bank[:,choice].mean()
    diff = refscore-paired.mean()
    omit = ((bank.sum(0)-bank).min(1) - (paired.sum()-paired))/(n-1)
    draws,mass = old.draws(n)
    rival = np.empty(len(draws))
    for j in range(0,len(draws),384):
        sl = slice(j,j+384)
        rival[sl] = (draws[sl]@bank).min(axis=1)
    gains = rival-draws@paired
    bad = int(mass[rival<=0].sum())
    return dict(winner=names[choice],prior=refscore,selected=paired.mean(),gain=diff,
                percent=100*diff/refscore if refscore else None,omit=omit.tolist(),
                absolute=old.limits(gains,mass),relative=old.limits(100*gains/rival,mass) if not bad else None,
                undefined=bad,draws=int(mass.sum()))


def check(bank,selected,item):
    n = len(bank)
    if n<=7:
        draws,mass = ref.exact_counts(n)
    else:
        draws = np.random.default_rng(876).multinomial(n,np.full(n,1/n),16384)/n
        mass = np.ones(len(draws),int)
    schedule = np.vstack([np.ones(n)/n,(1-np.eye(n))/(n-1),draws[::-1]])
    best = np.empty(len(schedule))
    for start in range(0,len(schedule),256):
        sl = slice(start,start+256)
        best[sl] = (bank.T@schedule[sl].T).min(0)
    gains = best-schedule@selected
    np.testing.assert_allclose(gains[:n+1],[item['gain'],*item['omit']],atol=2.e-12,rtol=0.)
    loss = best[n+1:]
    assert int(mass[::-1][loss<=0].sum())==item['undefined']
    for kind in ('absolute','relative'):
        values = gains[n+1:]
        if kind=='relative':
            if (loss<=0).any():
                assert item[kind] is None
                continue
            values = 100*values/loss
        for level,pair in ref.intervals(np.repeat(values,mass[::-1])).items():
            np.testing.assert_allclose(pair,item[kind][level],atol=1.e-9,rtol=0.)


def run():
    b.require(__debug__,'Use assertions')
    folder = m.HOME/'assessment'
    source = json.loads(b.checked(folder/'scores.json',SCORES).read_text())
    assert source['panels']['Granada']['all']['comparisons']['full']['winner']==PAIR
    records = {}
    for filename,pin in source['files'].items():
        matrix = b.load(b.checked(folder/filename,pin))
        prior = b.load(m.verified('assessment/'+filename))
        np.testing.assert_equal(matrix['units'],prior['units'])
        names = prior['labels'].tolist()+['incidence']
        assert len(names)==28204
        index = {name:i for i,name in enumerate(matrix['labels'])}
        archive = np.column_stack([prior['loss'],prior['candidate']])
        replay = matrix['loss'][:,[index[k] for k in names]]
        np.testing.assert_allclose(archive,replay,atol=2.e-12,rtol=0.)
        obs = matrix['loss'][:,index[PAIR]]
        item = compare(archive,obs,names)
        check(replay,obs,item)
        print(filename,item['percent'],item['relative'],flush=True)
        records[filename] = item
        del matrix,archive,prior,replay
    note = dict(study=922,hindsight=True,selected=PAIR,scores=SCORES,panels=records)
    print('Saved',m.save(m.HOME/'race_check.json',note))


if __name__=='__main__':
    run()
