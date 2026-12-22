"""938. Re-enter the original nominee after selecting the levels-only control."""
import itertools
import json
import numpy as np
from scripts import systems_division_recalibration as m
from scripts import systems_division_recalibration_score as score
from scripts import systems_division_history_race as previous
from scripts import systems_division_renewal as b

SCORES = '9abc3008fae4027e90beb49555bb596d19376f62a05c8daf66feee225c0495ec'
LEVELS,NOMINEE = 'recal_levels','recal_distribution'


def replace(f,y,p,ours,names,units,loss,candidate):
    labels = names+[a+'+'+c for a,c in itertools.combinations(names,2)]
    keep = [i for i,name in enumerate(labels) if LEVELS not in name.split('+')]
    inc = [i for i,name in enumerate(names) if name!=LEVELS]
    added = [NOMINEE]+[names[i]+'+'+NOMINEE for i in inc]
    pairs = np.empty((len(units),len(inc)))
    for j,key in enumerate(units):
        take = np.flatnonzero(f==key)
        a,c = p[take][:,inc],ours[take,None]
        distance = np.mean((a-c)**2,axis=0)
        pairs[j] = .5*(loss[j,inc]+candidate[j])-.25*distance
        direct = np.mean((.5*(a+c)-y[take,None])**2,axis=0)
        np.testing.assert_allclose(direct,pairs[j],atol=2.e-12,rtol=0.)
    return [labels[i] for i in keep]+added,np.column_stack([loss[:,keep],candidate,pairs]),added


def run():
    assert __debug__
    source = json.loads(b.checked(score.OUT/'scores.json',SCORES).read_text())
    issued = json.loads(b.checked(m.HOME/'issued.json',source['issued']).read_text())
    assert source['panels']['Clemson20']['all']['comparisons']['full']['winner']==LEVELS
    m.freeze(source['lock'])
    records,files = {},{}
    for site in b.SITES:
        f,h,lag,names,p,ours,_ = score.source(site,issued)
        for mask,use in [('all',np.ones(len(f),bool)),('resolved',lag>=0)]:
            key = site+'_'+mask
            file = key+'.npz'
            packet = b.load(b.checked(score.OUT/file,source['files'][file]))
            labels,bank,extra = replace(f[use],lag[use]>0,p if mask=='all' else p[use],ours[use],names,
                                        packet['units'],packet['loss'],packet['candidate'])
            assert len(bank.T)==len(set(labels))==35778
            path = m.HOME/('new_pairs_'+file)
            with path.open('xb') as stream:
                np.savez(stream,units=packet['units'],labels=extra,loss=bank[:,-len(extra):])
            files[path.name] = b.digest(path)
            ix = {name:i for i,name in enumerate(labels)}
            historical = b.load(m.previous('assessment/'+file))
            prior = historical['labels'].tolist()+['context_odds']
            np.testing.assert_equal(packet['units'],historical['units'])
            earlier = np.column_stack([historical['loss'],historical['candidate']])
            np.testing.assert_allclose(earlier,bank[:,[ix[k] for k in prior]],rtol=0.,atol=2.e-12)
            selected = packet['loss'][:,names.index(LEVELS)]
            rows = {}
            def examine(label,matrix,methods):
                item = previous.compare(matrix,selected,methods)
                previous.check(matrix,selected,item)
                item['rank'] = int(np.sum(matrix.mean(0)<selected.mean()))+1
                rows[label] = item
            examine('full',bank,labels)
            examine('earlier',earlier,prior)
            for k in (NOMINEE,'context_odds','recal_base'):
                examine(k,bank[:,[ix[k]]],[k])
            print(key,rows['full']['rank'],rows['full']['percent'],rows['earlier']['percent'],flush=True)
            records[key] = rows
            del packet,historical,bank,earlier
        del p
    note = dict(study=938,hindsight=True,selected=LEVELS,scores=SCORES,panels=records,files=files)
    print('Saved',m.parent.parent.save(m.HOME/'levels.json',note))


if __name__=='__main__':
    run()
