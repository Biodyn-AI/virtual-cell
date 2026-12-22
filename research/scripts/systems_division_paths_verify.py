"""Recompute the signed areas, reload all seven models and replay every paired contrast."""
import itertools
import json
from pathlib import Path
import sys
import numpy as np
import xgboost as xgb
from scripts import systems_division_paths as m
from scripts import systems_division_paths_score as scoring
from scripts import systems_division_population_verify as audit
from scripts.systems_division_recalibration_verify import images
from scripts.systems_division_renewal_verify import pinned

assert __debug__


def designs(x,seq,mask,site,training_precision=False):
    # Check every ordered pair explicitly, using newest-first storage.
    step = seq[:,:-1].astype(float)-seq[:,1:]
    speed = np.hypot(step[:,:,2],step[:,:,3]) if training_precision else np.linalg.norm(step[:,:,2:],axis=2)
    dx = np.stack((mask[:,1:],step[:,:,0],step[:,:,1],speed),axis=-1)
    dx[~mask[:,1:]] = 0.
    prefix = np.column_stack((x[:,1:],np.tile([site==label for label in ('Clemson20','Granada','Clemson10')],(len(x),1))))
    both = [prefix]
    unordered = [prefix]
    for width in (4,16):
        block = dx[:,:width]
        if training_precision:
            # Preserve the non-associative operation order seen at tree fitting.
            block = block[:,::-1].copy()
            prefix_sum = np.add.accumulate(block,axis=1)
            cross = np.matmul(np.swapaxes(prefix_sum-block,1,2),block)
        i,j = np.tril_indices(width,-1)
        totals = np.column_stack((block.sum(1),abs(block).sum(1)))
        oriented,symmetric = [],[]
        for a,b in itertools.combinations(range(4),2):
            if training_precision:
                forward,reverse = cross[:,a,b],cross[:,b,a]
            else:
                forward = (block[:,i,a]*block[:,j,b]).sum(1)
                reverse = (block[:,i,b]*block[:,j,a]).sum(1)
            oriented.append(forward-reverse)
            symmetric.append(forward+reverse)
        both.extend((totals,*oriented))
        unordered.extend((totals,*symmetric))
    ordered = np.column_stack(both).astype('f')
    return dict(joint=ordered,binary=ordered,short=ordered[:,:46],
                unsigned=np.column_stack(unordered).astype('f'))


def by_outcome(field,lag,cut,p,q):
    # Each category contributes to the same whole-recording denominator.
    category = np.select((lag<0,lag==0,lag<=cut),(0,1,2),default=3)
    units,idx,count = np.unique(field,return_inverse=True,return_counts=True)
    improvement = (q-p)*(q+p-2.*(lag>0))
    return np.bincount(4*idx+category,improvement,minlength=4*len(units)).reshape(-1,4)/count[:,None]


def replay(site,issued,packet,names,bank,truth):
    x,lag,ids,history = m.sources(site)
    n = len(lag)
    for k,value in ids.items():
        np.testing.assert_equal(value,packet[k])
    q = x[n:]
    def rebuild(precision):
        chunks = []
        for start in range(n,len(x),4096):
            sl = slice(start,start+4096)
            chunks.append(designs(x[sl],history['seq'][sl],history['mask'][sl],site,precision))
        return {k:np.vstack([v[k] for v in chunks]) for k in chunks[0]}
    explicit,design = rebuild(False),rebuild(True)
    discrepancies = {}
    for k,value in design.items():
        np.testing.assert_allclose(value,explicit[k],rtol=1.e-6,atol=1.e-6)
        gap = abs(value-explicit[k])
        discrepancies[k] = dict(max_feature=float(gap.max()),changed_features=int((gap>0).sum()))
    # Cover all pilot columns independently on a systematic sample, including both ends.
    rows = np.unique(np.r_[0:len(lag):257,n-1])
    seq,mask = history['seq'][rows],history['mask'][rows]
    original = m.features(x[rows],site,dict(seq=seq,mask=mask))
    for k,ref in designs(x[rows],seq,mask,site).items():
        np.testing.assert_allclose(ref,original[:,m.column_ids(k)],rtol=1.e-6,atol=1.e-6)
    del history
    def predict(k,part):
        name = f'{k}_{part}.ubj'
        model = xgb.Booster(params={'nthread':1})
        model.load_model(pinned(m.HOME/name,issued['models'][name]['file']))
        assert model.num_boosted_rounds()==140
        values = np.array([model.predict(xgb.DMatrix(d[k],nthread=1)) for d in (design,explicit)],float)
        rows = np.flatnonzero(values[0]!=values[1])
        # Every changed prediction must cross a split threshold of this tree ensemble.
        if len(rows):
            trees = json.loads(model.save_raw(raw_format='json'))['learner']['gradient_booster']['model']['trees']
            crossed = set()
            for row in rows:
                a,b = design[k][row],explicit[k][row]
                for tree in trees:
                    node = 0
                    while tree['left_children'][node]!=-1:
                        j = tree['split_indices'][node]
                        threshold = np.float32(tree['split_conditions'][node])
                        if (a[j]<threshold)!=(b[j]<threshold):
                            crossed.add(int(row))
                            break
                        side = 'left_children' if a[j]<threshold else 'right_children'
                        node = tree[side][node]
                    if row in crossed:
                        break
            assert crossed==set(rows)
        discrepancies[k][part+'_changed'] = int(len(rows))
        return values
    estimates = {'binary':predict('binary','any')}
    for k in ('joint','unsigned','short'):
        estimates[k] = 1-(1-predict(k,'early'))*(1-predict(k,'later'))
    count = np.count_nonzero((lag>0)&(np.remainder(x[:n,0],2)==0))
    weight = count/(count+512.)
    lookup = lambda name:bank[:,names.index(name)]
    a = weight*lookup('maturity_early')+(1-weight)*(lookup('axes_average')+lookup('robust_cool'))/2
    def assemble(version):
        raw = estimates['joint'][version]
        rotate = raw.copy()
        for ix in images(ids['field'],ids['hour']):
            rotate[ix] = raw[np.roll(ix,1)]
        direct = [estimates[k][version] for k in ('unsigned','short','binary')]
        return np.column_stack([*(a+.35*(r-a) for r in direct),a,*direct,raw,
                                a+.175*(raw-a),a+.35*(rotate-a),a+.35*(raw-a)])
    expected,alternate = assemble(0),assemble(1)
    gap = abs(expected-alternate)
    delta = by_outcome(ids['field'],truth,1 if site=='Granada' else 2,expected[:,-1],alternate[:,-1])
    sensitivity = dict(features=discrepancies,changed=(gap>1.e-12).sum(0).tolist(),
                       max_change=gap.max(0).tolist(),alternate_excess=delta.sum(1).mean())
    error = abs(expected-packet['pred'])
    assert error.max()<1.e-12,(site,error.max(),np.count_nonzero(error>1.e-12))
    return dict(queries=len(q),pilot_checked=len(rows),count=count,forecast_error=error.max(),precision=sensitivity)


def roster(names):
    previous,_,groups = audit.roster(names[:384])
    i,j = np.triu_indices(504,1)
    labels = names+[names[a]+'+'+names[b] for a,b in zip(i,j)]
    positions = {key:k for k,key in enumerate(labels)}
    assert len(positions)==len(labels)==127260
    remap = np.array([positions[k] for k in previous])
    fields = {k:remap[v] for k,v in groups.items() if k!='refits'}
    fields.update(full=np.arange(127260),singles=np.arange(504))
    for study,last in [(994,384),(995,395),(996,406),(1000,416),(1001,427),(1007,438),
                       (1010,449),(1014,460),(1015,471),(1017,482),(1021,493)]:
        fields['history'+str(study)] = np.r_[0:last+1,504+np.flatnonzero(j<last)]
    fields['refits'] = np.array([positions[k] for k in ('paths_unsigned','paths_short','paths_unsigned+paths_short')])
    return labels,fields


def verify(pin):
    score = json.loads(pinned(scoring.OUT/'scores.json',pin).read_bytes())
    issued = json.loads(pinned(m.HOME/'issued.json',score['issued']).read_bytes())
    assert score['study']==issued['study']==1028 and score['lock']==issued['lock']
    assert issued['names']==list(m.NAMES) and issued['prior']==m.PRIOR and score['prior']==m.SCORES
    for rel,digest in m.b.manifest(m.HOME/'assessment.sha256',score['assessment']).items():
        pinned(m.HOME/rel,digest)
        pinned(Path(rel).relative_to('repo'),digest)
    source = scoring.ancestors(score['lock'])
    report = {}
    for site,entry in issued['sites'].items():
        packet = m.b.load(pinned(m.HOME/(site+'.npz'),entry['file']))
        f,h,lag,names,bank,previous,_ = scoring.history(site,source)
        for k in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[k],previous[k])
        np.testing.assert_equal(packet['names'],m.NAMES)
        row = replay(site,issued,packet,names,bank,lag)
        names.extend(m.NAMES[:-1])
        labels,fields = roster(names)
        p = np.column_stack((bank,packet['pred'][:,:-1]))
        del bank
        own = packet['pred'][:,-1]
        cut = 1 if site=='Granada' else 2
        checks = score['panels'][site]['all']['comparisons']
        contributions = {}
        for k in ('paths_anchor','paths_unsigned','paths_short','paths_binary','phase_anchor','axes_joint'):
            change = by_outcome(f,lag,cut,own,p[:,names.index(k)])
            np.testing.assert_allclose(change.sum(1).mean(),checks[k]['gain'],atol=1.e-12,rtol=0.)
            contributions[k] = change.tolist()
        row['by_outcome'] = contributions
        print(site,row['forecast_error'],flush=True)
        for tag in ('all','resolved'):
            name = site+'_'+tag+'.npz'
            saved = m.b.load(pinned(scoring.OUT/name,score['files'][name]))
            row[tag] = audit.prior.probabilities(f,h,lag,p,own,tag,saved,score['panels'][site][tag],names,labels,fields)
            print(site,tag,row[tag],flush=True)
            del saved
        report[site] = row
        del p
    both = [score['panels'][k]['all']['comparisons'] for k in ('Clemson20','Granada')]
    assert score['passed']==all(t['full']['absolute']['99375'][0]>0 and t['full']['omission'][0]>0 and
                               t['assignment']['absolute']['975'][0]>0 for t in both)
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in both) for k in ['refits',*m.NAMES[:-1]]}
    assert score['component_checks']==checks
    assert score['joint']==all(checks[k] for k in ('refits','paths_anchor','paths_binary','paths_rotate'))
    note = dict(study=1028,scores=pin,records=report,decisions=True)
    print('Verified',m.save(m.HOME/'verification.json',note),flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
