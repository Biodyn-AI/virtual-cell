"""993 supplement. Additive, signed count contributions under the original denominator."""
from pathlib import Path
import csv
import gzip
import json
import sys
import numpy as np

from scripts.systems_citrate_convolution_score import model,old,checked,record
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

PLAN = '2daf7198a5b130c0751181bf9e92c1542da9b90ebcdc1b88787eefbbcaec5e81'
DOC = 'docs/systems_citrate_convolution_positions_plan.md'
CODE = ('scripts/systems_citrate_convolution_positions.py','tests/test_systems_citrate_convolution_positions.py')


def hidden(measured,conditional,valid):
    """Use the true mass only after prediction. Pad unavailable channels with zero."""
    amount = measured.sum(2)
    absolute = conditional*amount[:,:,None,None]
    contrib = .5*abs(absolute-measured[:,:,None,:])*valid[:,:,None,None]
    return contrib.sum(1)/valid.sum(1)[:,None,None]


def decompose(d,values,W,freq):
    people = old.average(d,values)
    gains = W@people
    n = len(people)
    spans = [(str(z),gains[n+1:n+1+z],None) for z in old.sampling.DRAWS]
    if len(freq):
        spans.append(('exact',gains[-len(freq):],freq))
    intervals = {name:[old.intervals(v,f) for v in sample.T] for name,sample,f in spans}
    return dict(contributions=gains[0].tolist(),omissions=gains[1:n+1].tolist(),intervals=intervals)


def panel(root,site,latest,previous,stats,drops):
    sets = model.sets
    archived = root.parent/'2026-12-19-systems-citrate-percentile'
    earlier = record(root.parent/sets.FOLDER/'issued.json',sets.PREV)['sites'][site]
    roster = record(root.parent/'2026-12-19-systems-citrate-subsets'/'issued.json',model.pools.PARENT)
    d,y,rows,designs = sets.aligned(root,site,earlier)
    widths = [v[1] for v in sets.model.LAYOUT[site].values()]
    full = designs[tuple(roster['sites'][site]['measurements'])]
    ctx = model.latent.contexts(full,widths,31+sum(2*w-1 for w in widths))
    valid = ctx['valid']
    W,freq = old.sampling.schedule(len(np.unique(d)))
    scores = {'TV':{},'aux':{}}
    def extract(folder,summary,targets):
        path = checked(folder/(site+'_pred.npz'),summary['sites'][site]['file'])
        with np.load(path) as f:
            np.testing.assert_equal(f['rows'],rows)
            np.testing.assert_equal(f['valid'],valid)
            terms = hidden(ctx['x'][:,:,1:],f['conditional'],valid)
            np.testing.assert_allclose(terms.sum(2),f['aux'].sum(1)/valid.sum(1,keepdims=True),
                                       atol=1.e-12,rtol=0.)
            for label,alias in targets:
                j = f['names'].tolist().index(label)
                scores['TV'][label] = .5*abs(f['pred'][j]-y)
                scores['aux'][alias] = terms[:,j]
    extract(archived,previous,[('percentile985/count_axis','count_axis'),('percentile985','full985')])
    extract(root,latest,list(zip(model.NAMES[:3],model.MODES[:3]))+[(model.NAMES[-1],'full')])
    output = {}
    gap = 0.
    for endpoint,nominee in zip(('TV','aux'),('convolution993','full'),strict=True):
        field = scores[endpoint]
        ours = field.pop(nominee)
        output[endpoint] = {}
        for label,rival in field.items():
            entry = decompose(d,rival-ours,W,freq)
            # Recover the total independently from the signed registration.
            expected = stats[site,endpoint,label]
            omissions = [drops[site,endpoint,label,k] for k in range(W.shape[1])]
            actual = [sum(entry['contributions']),*np.sum(entry['omissions'],axis=1)]
            gap = max(gap,float(abs(np.r_[expected,omissions]-actual).max()))
            require(gap<1.e-12,'Published total does not agree with decomposition')
            output[endpoint][label] = entry
    output['largest_difference'] = gap
    return output


def run(root,review_pin):
    lock = {line[66:]:line[:64] for line in (root/'positions.sha256').read_text().splitlines()}
    require(__debug__ and lock=={**{k:digest(REPO/k) for k in CODE},DOC:PLAN} and
            digest(REPO/DOC)==PLAN,'Supplement changed')
    review = record(root/'review.json',review_pin)
    latest = record(root/'issued.json',review['issue'])
    previous = record(root.parent/'2026-12-19-systems-citrate-percentile'/'issued.json',model.PRIOR_ISSUE)
    scores = root/'scores'
    ledger = record(scores/'assessment.json',review['assessment'])
    require(ledger['predictions']==review['issue'] and ledger['study']==993 and
            ledger['code']=={k:digest(REPO/k) for k in model.CODE},'Wrong comparison')
    aux = record(scores/'auxiliary.json',ledger['auxiliary_sha256'])
    def aligned_rows(key,aux_key):
        with gzip.open(checked(scores/(key+'.csv.gz'),ledger[key+'_sha256']),'rt') as f:
            yield from csv.DictReader(f)
        for group in aux['sites'].values():
            yield from group[aux_key]
    stats = {(k['site'],k['endpoint'],k['comparison']):float(k['gain'])
             for k in aligned_rows('summary','intervals')
             if float(k['margin'])==0 and k['method']=='sample' and int(k['draws'])==65536}
    drops = {(k['site'],k['endpoint'],k['comparison'],int(k['omitted'])):float(k['gain'])
             for k in aligned_rows('omissions','omissions')}
    sites = {s:panel(root,s,latest,previous,stats,drops) for s in SITES}
    path = root/'positions.json'
    with path.open('x') as out:
        json.dump(dict(plan=PLAN,review=review_pin,study=993,sites=sites),out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),sys.argv[2])
