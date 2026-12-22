"""Descriptive decomposition of study 994 errors within and between images."""
import json
import numpy as np
from scripts import systems_division_population as m
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as sampling
from scripts import systems_division_trajectories as archive

PIN = '6712f2c54a228f85d69b8615f2ac2a43026af022a374bb50b980ba4efc540414'


def partition(p,y,f,h):
    """Mean squared residual = squared mean + mean squared centered residual."""
    record,idx,count = np.unique(f,return_inverse=True,return_counts=True)
    by_record = np.zeros((len(record),p.shape[1],3))
    for ix in m.old.images(f,h):
        residual = p[ix]-y[ix,None]
        mean = residual.mean(0)
        by_record[idx[ix[0]]] += np.array([(residual**2).sum(0),len(ix)*mean**2,
                                          ((residual-mean)**2).sum(0)]).T
    by_record /= count[:,None,None]
    np.testing.assert_allclose(by_record[:,:,0],by_record[:,:,1:].sum(2),atol=2.e-14,rtol=0.)
    return by_record


def compare(loss,weights,mass):
    out = {}
    for i,name in enumerate(('total','frame_mean','within_frame')):
        own,rival = loss[:,:,i].T
        diff = rival-own
        base = weights@rival
        gain = weights@diff
        out[name] = dict(own=own.mean(),rival=rival.mean(),gain=diff.mean(),
                         omissions=((diff.sum()-diff)/(len(diff)-1)).tolist(),
                         intervals=sampling.limits(gain,mass))
        if i==0:
            out[name]['percent'] = 100*diff.mean()/rival.mean()
            out[name]['relative'] = None if base.min()<=0 else sampling.limits(100*gain/base,mass)
    return out


def run():
    assert __debug__
    receipt = json.loads(b.checked(m.HOME/'assessment/scores.json',PIN).read_text())
    issued = json.loads(b.checked(m.HOME/'issued.json',receipt['issued']).read_text())
    panels = {}
    for site in b.SITES:
        name = site+'.npz'
        packet = b.load(b.checked(m.HOME/name,issued['files'][name]))
        duel = b.load(m.prior.previous(name))
        earlier = b.load(m.prior.parent.parent.previous(name))
        rel = 'assessment/'+name
        path = b.checked(b.HOME/rel,b.manifest(b.HOME/'SHA256SUMS',archive.PRIOR)[rel])
        with np.load(path) as old:
            y = (old['lag']>0).astype(float)
            for k in ('field','hour'):
                np.testing.assert_equal(packet[k],old[k])
        keys,columns = [],[]
        for forecasts,tags in [(packet,('population_raw','population_raw_alone','population_raw_short',
                                       'population_joint','population_alone','population_short')),
                               (earlier,('memory_raw',)),(duel,('duel_joint',))]:
            np.testing.assert_equal(packet['key'],forecasts['key'])
            for k in tags:
                keys.append(k)
                columns.append(forecasts['pred'][:,forecasts['names'].tolist().index(k)])
        loss = partition(np.column_stack(columns),y,packet['field'],packet['hour'])
        prior = receipt['panels'][site]['all']
        for j,k in enumerate(keys):
            expected = prior['nominee'] if k=='population_joint' else prior['comparisons'][k]['brier']
            assert abs(loss[:,j,0].mean()-expected)<1.e-12
        w,mass = sampling.draws(len(loss))
        panels[site] = {}
        for own,rival in [(0,1),(0,2),(0,6),(3,4),(3,5),(3,7)]:
            panels[site][keys[own]+' vs '+keys[rival]] = compare(loss[:,[own,rival]],w,mass)
    print('Partition',m.save(m.HOME/'partition.json',dict(study=994,scores=PIN,panels=panels)))


if __name__=='__main__':
    run()
