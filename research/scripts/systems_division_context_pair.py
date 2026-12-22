"""Post hoc comparison of the selected Granada pair on all six historical panels."""
import json
import numpy as np
from scripts import systems_division_context as m
from scripts import systems_division_history_race as previous
from scripts import systems_division_renewal as b

SCORES = 'b497afc593e42e179771d104f77ea5e176d936828d4d0356d18456a834610d65'
PAIR = 'ctx_lag+ctx_fixed'


def compare(loss,labels,archive,names):
    index = {name:i for i,name in enumerate(labels)}
    paired = loss[:,index[PAIR]]
    earlier = loss[:,[index[k] for k in names]]
    np.testing.assert_allclose(archive,earlier,rtol=0.,atol=2.e-12)
    anchor = loss[:,[index['ctx_anchor']]]
    prior = previous.compare(archive,paired,names)
    matched = previous.compare(anchor,paired,['ctx_anchor'])
    previous.check(earlier,paired,prior)
    previous.check(anchor,paired,matched)
    return dict(earlier=prior,anchor=matched)


def run():
    b.require(__debug__,'Use assertions')
    folder = m.HOME/'assessment'
    source = json.loads(b.checked(folder/'scores.json',SCORES).read_text())
    assert source['panels']['Granada']['all']['comparisons']['full']['winner']==PAIR
    records = {}
    for filename,pin in source['files'].items():
        matrix = b.load(b.checked(folder/filename,pin))
        prior = b.load(m.previous('assessment/'+filename))
        np.testing.assert_equal(matrix['units'],prior['units'])
        names = prior['labels'].tolist()+['history_hazard']
        assert len(names)==30629
        earlier = np.column_stack([prior['loss'],prior['candidate']])
        item = compare(matrix['loss'],matrix['labels'].tolist(),earlier,names)
        records[filename] = item
        print(filename,item['earlier']['percent'],item['anchor']['percent'],flush=True)
        del matrix,earlier,prior
    assert len(records)==6
    note = dict(study=932,hindsight=True,selected=PAIR,scores=SCORES,panels=records)
    print('Saved',m.parent.save(m.HOME/'pair_check.json',note))


if __name__=='__main__':
    run()
