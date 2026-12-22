"""1006. Compare hidden-profile reconstruction with the full and common target sets."""
import json
import sys
import numpy as np
from scripts import systems_compound_partners as m
from scripts import systems_citrate_kriging_audit as audit
from scripts import systems_citrate_joint_test as scoring
from scripts import systems_division_renewal as b
from scripts import systems_compound_transport_score as history

PARENT = '1c2ee4fc1475eaf6ab3ccab77cde421630cc49892126a0481eb928a0f43b9bb3'
LABELS = [*history.LABELS,*m.NAMES]
GROUPS = dict(field=range(60),older=range(53),kriging=range(46),before=range(38),controls=range(53,60))


def select(values,labels,cols):
    winner = cols[values[0,cols].argmin()]
    return labels[winner],values[:,cols].min(1)


def decision(panels):
    favorable = []
    for site,entry in panels.items():
        rows = [r for r in entry['checks'] if r['comparison']=='field' and r['margin']==0.]
        schedules = {('sample',16384),('sample',65536)}
        if site=='Michigan':
            schedules.add(('exact',6435))
        assert {(r['method'],r['draws']) for r in rows}==schedules and len(rows)==len(schedules)
        if any(r['upper975']<0 for r in rows):
            return False
        if all(min(r['gain'],r['lower975'],r['min_omit'])>0 for r in rows):
            favorable.append(site)
    return 'Michigan' in favorable and len(favorable)>=2


def compare(site,loss):
    n = len(loss)
    w,freq = scoring.sampling.schedule(n)
    values = w@loss
    checks,omissions = [],[]
    choices = {k:[i] for i,k in enumerate(LABELS[:-1])}
    choices.update(GROUPS)
    assert len(choices)==65 and len(LABELS)==len(set(LABELS))==61
    for key,ids in choices.items():
        label,minimum = select(values,LABELS,ids)
        # Request the exact Michigan schedule for every reselected group.
        tag = 'field' if key in GROUPS else key
        a,c = scoring.contrast(site,'TV',tag,values[:,-1],minimum,n,freq,label,len(ids))
        for row in a+c:
            row['comparison'] = key
        checks.extend(a)
        omissions.extend(c)
    return dict(checks=checks,omissions=omissions)


def panel(site,issued,earlier):
    d,rows,compounds,labels = m.inputs(site)
    filename = site+'_pred.npz'
    packet = b.load(b.checked(m.HOME/filename,issued['sites'][site]['file']))
    with np.load(b.checked(m.OLDER/filename,earlier['sites'][site]['file'])) as old:
        np.testing.assert_equal(old['names'],m.parent.NAMES)
        for k,r in [('rows',rows),('compounds',labels),('valid',packet['valid'])]:
            np.testing.assert_equal(old[k],r)
            np.testing.assert_equal(packet[k],r)
    record = m.prior.sets.record(m.OLDER/'scores.json',PARENT)
    assert record['issue']==m.ISSUE
    with np.load(b.checked(m.OLDER/(site+'_scores.npz'),record['sites'][site]['file'])) as old:
        np.testing.assert_equal(old['labels'],history.LABELS)
        previous = old['loss']
    np.testing.assert_equal(packet['names'],m.NAMES)
    measured = np.zeros((len(d),len(labels),6))
    for j,z in enumerate(compounds):
        measured[:,j,:z.shape[1]] = z[:len(d)]
    valid = packet['valid']
    new = m.prior.latent.masked_loss(dict(x=measured,valid=valid),packet['pred'])
    loss = np.concatenate((previous,new),axis=2)
    assert loss.shape==(len(d),len(labels),61) and not loss[~valid].any()
    assert loss.min()>=0 and loss.max()<=1.+1.e-12
    assert labels[:6]==m.prior.CORE and len(set(labels))==len(labels)
    masks = dict(shared=valid&np.isin(labels,m.prior.CORE),all=valid)
    matrices = {key:audit.people(d,loss,mask,None) for key,mask in masks.items()}
    roster = {key:compare(site,matrix) for key,matrix in matrices.items()}
    file = m.store_npz(m.HOME/(site+'_scores.npz'),labels=LABELS,loss=loss,**matrices)
    print(site,[tuple((r['winner'],round(r['gain_pct'],3)) for r in entry['checks']
                       if r['margin']==0 and r['draws']==65536 and r['comparison'] in GROUPS)
                for entry in roster.values()],flush=True)
    return dict(file=file,rosters=roster)


def run(pin,issue,assessment):
    earlier = m.check('frozen',pin)
    m.check('assessment',assessment)
    receipt = m.prior.sets.record(m.HOME/'issued.json',issue)
    assert receipt['lock']==pin and receipt['prior']==m.ISSUE and receipt['study']==1006
    sites = {s:panel(s,receipt,earlier) for s in m.prior.SITES}
    passes = {k:decision({s:v['rosters'][k] for s,v in sites.items()}) for k in ('shared','all')}
    note = dict(study=1006,parent=PARENT,issue=issue,assessment=assessment,sites=sites,passes=passes)
    path = m.HOME/'scores.json'
    with path.open('x') as out:
        json.dump(note,out,indent=2,allow_nan=False)
    print('Saved',b.digest(path),passes,flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
