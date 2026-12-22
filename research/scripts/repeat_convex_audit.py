"""Retrospective bounds on all convex mixtures of archived individual forecasts."""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import csv
import gzip
import io
import json

import ijson
import numpy as np

from scripts import repeat_oracle_audit as fixed


def reconstruct(scores,names,roster):
    """Recover mean residual products using each pair's mean prediction loss."""
    if len(set(roster))!=len(roster) or not set(roster)<=set(names) or 'population' in roster:
        raise ValueError('Missing, duplicate or ineligible predictor')
    index = {name:i for i,name in enumerate(names)}
    a,b = np.triu_indices(len(roster),1)
    singles = scores[:,[index[k] for k in roster]]
    pairs = []
    for i,j in zip(a,b):
        left,right = roster[i],roster[j]
        keys = [k for k in (left+'+'+right,right+'+'+left) if k in index]
        if len(keys)!=1:
            raise ValueError('Each midpoint must occur exactly once')
        pairs.append(index[keys[0]])
    gram = np.zeros((len(scores),len(roster),len(roster)))
    gram[:,a,b] = gram[:,b,a] = 2*scores[:,pairs]-.5*(singles[:,a]+singles[:,b])
    i = np.arange(len(roster))
    gram[:,i,i] = singles
    return gram


def optimum(gram,tolerance=2.e-10):
    """Minimize w'Gw on the probability simplex. Bound the minimum by a tangent plane."""
    if (gram.ndim!=2 or len(gram)==0 or gram.shape[1]!=len(gram) or not np.isfinite(gram).all()
            or np.max(abs(gram-gram.T))>1.e-12 or np.linalg.eigvalsh(gram)[0]<-1.e-11):
        raise ValueError('Invalid residual matrix')
    weights = np.zeros(len(gram))
    weights[gram.diagonal().argmin()] = 1.
    support = weights>0
    for _ in range(10*len(gram)+20):
        grad = gram@weights
        upper = weights@grad
        # The linear part is minimized by a single vertex. Allow for small
        # negative eigenvalues from rounded midpoints (squared distance <= 2).
        lower = 2*grad.min()-upper-2.e-11
        if upper-lower<=tolerance:
            return weights,float(lower),float(upper)
        support[grad.argmin()] = True
        # Solve the equality-constrained problem on this face. If its solution
        # lies outside, stop at the first weight to hit zero and shrink the face.
        for _ in range(len(gram)+1):
            ids = np.flatnonzero(support)
            system = np.ones((len(ids)+1,len(ids)+1))
            # Redundant averages can make the face singular. Stabilize the search
            # only. Both bounds above always use the original unmodified scores.
            system[:-1,:-1] = gram[np.ix_(ids,ids)]+2.5e-11*np.eye(len(ids))
            system[-1,-1] = 0.
            target = np.zeros(len(ids)+1)
            target[-1] = 1.
            solution = np.linalg.solve(system,target)[:-1]
            current = weights[ids]
            negative = solution < -1.e-12
            if not negative.any():
                weights[ids] = solution.clip(0.)
                weights /= weights.sum()
                support = weights>0
                break
            step = np.min(current[negative]/(current-solution)[negative])
            weights[ids] = current+step*(solution-current)
            weights[weights<1.e-13] = 0.
            weights /= weights.sum()
            support = weights>0
    raise ArithmeticError('No verified optimum')


def compare(fields,population,roster):
    """Give the comparator hindsight at two resolutions, plus an omitted-site control."""
    means = {k:g.mean(0) for k,g in fields.items()}
    def entries(w):
        return {name:float(val) for name,val in zip(roster,w,strict=True) if val>0}
    summaries = {}
    for site,grams in fields.items():
        candidate = population[site]
        fits = [optimum(g) for g in grams]
        lower,upper = np.array([row[1:] for row in fits]).T
        cohort,lo,hi = optimum(means[site])
        # Never fit using either UCSF subset when predicting the other.
        sources = [g for k,g in means.items() if k!='HCC_all' and k!=site
                   and not (k=='HCC' and site=='HCC_all')]
        transfer = optimum(np.mean(sources,0))[0]
        loss = np.einsum('i,nij,j->n',transfer,grams,transfer)
        if lower.mean()>hi+1.e-10 or lo>loss.mean()+1.e-10:
            raise ArithmeticError('Inverted oracle ordering')
        summaries[site] = dict(wins=int((candidate<lower).sum()),losses=int((candidate>upper).sum()),
            population=candidate.tolist(),lower=lower.tolist(),upper=upper.tolist(),
            weights=[entries(item[0]) for item in fits],cohort=dict(lower=lo,upper=hi,weights=entries(cohort)),
            transfer_weights=entries(transfer),transfer_loss=loss.tolist())
    return summaries


def targetwise(scores,names,candidates,roster):
    """Fit one set of weights per marker, but resample whole people in the analysis."""
    by_target = []
    for j in range(next(iter(scores.values())).shape[1]):
        fields = {k:reconstruct(x[:,j],names,roster) for k,x in scores.items()}
        by_target.append(compare(fields,{k:x[:,j] for k,x in candidates.items()},roster))
    summary = {}
    for site in scores:
        rows = [part[site] for part in by_target]
        avg = {k:np.mean([row[k] for row in rows],axis=0) for k in ('lower','upper','transfer_loss','population')}
        summary[site] = dict(wins=int((avg['population']<avg['lower']).sum()),
                             losses=int((avg['population']>avg['upper']).sum()),
                             **{k:v.tolist() for k,v in avg.items()},
                             cohort={k:float(np.mean([row['cohort'][k] for row in rows])) for k in ('lower','upper')},
                             transfer_weights=[r['transfer_weights'] for r in rows],
                             marker_results=rows)
    return summary


def marker_inputs(folder,banks,roster,markers):
    """Check all archived averages before retaining just the original singles and midpoints."""
    names = [*roster,*(a+'+'+b for a,b in combinations(roster,2))]
    scores,candidates = {},{}
    for stem,sizes in fixed.SIZES.items():
        keys = {f'sites.{s}.marker_scores.item.item.item':s for s in sizes}
        columns,buffer = {},{}
        for site,n in sizes.items():
            idx = {key:i for i,key in enumerate(banks[site][1])}
            columns[site] = [idx[k] for k in names+['population']]
            scores[site] = np.empty((n,len(markers),len(names)))
            candidates[site] = np.empty((n,len(markers)))
            buffer[site] = np.empty((len(markers),len(idx)))
        counts = dict.fromkeys(sizes,0)
        order = []
        with gzip.open(folder/f'repeat_{stem}_scores.json.gz') as stream:
            for key,_,value in ijson.parse(stream,use_float=True):
                if key=='markers.item':
                    order.append(value)
                site = keys.get(key)
                if site is None:
                    continue
                block = buffer[site]
                donor,offset = divmod(counts[site],block.size)
                block.flat[offset] = value
                counts[site] += 1
                if offset+1==block.size:
                    np.testing.assert_allclose(block.mean(0),banks[site][2][donor],atol=2.e-14,rtol=0.)
                    selected = block[:,columns[site]]
                    scores[site][donor] = selected[:,:-1]
                    candidates[site][donor] = selected[:,-1]
        if order!=markers or any(counts[s]!=n*buffer[s].size for s,n in sizes.items()):
            raise ValueError('Marker order or measurement count changed')
    return scores,names,candidates


def summaries(controls,draws=fixed.DRAWS):
    def summarize(metric):
        paired = {}
        for site,record in controls['conventional'].items():
            other = controls['original'][site]
            np.testing.assert_array_equal(record['population'],other['population'])
            paired[site] = np.column_stack([record['population'],record[metric],other[metric]])
        return fixed.summarize(paired,draws=draws)
    return dict(lower=summarize('lower'),upper=summarize('upper'),transfer=summarize('transfer_loss'))


def summary_rows(details,scope,*,draws=fixed.DRAWS,report=None):
    records = report if report is not None else summaries(details,draws)
    for mode,lo,hi in [('hindsight','lower','upper'),('other_cohorts','transfer','transfer')]:
        for site,group in records[lo].items():
            for name in ('conventional','original'):
                low,high = group[name],records[hi][site][name]
                if low['wins']!=high['wins'] or high['oracle_loss']-low['oracle_loss']>2.e-10:
                    raise ArithmeticError('Unresolved numerical uncertainty')
                row = dict(scope=scope,fit=mode,site=site,field=name,donors=group['donors'],
                           wins=low['wins'],population=group['population_loss'],
                           rival_lower=low['oracle_loss'],rival_upper=high['oracle_loss'],
                           percent=low['percent'])
                for level in ('95','97_5','99_375'):
                    row['lower_'+level] = low['percent'+level][0]
                    row['upper_'+level] = high['percent'+level][1]
                yield row


def run(folder,*,per_marker=False):
    receipt = json.loads((folder/'repeat_population_retrospective_recovery.json').read_bytes())
    key = 'results/repeat_population_retrospective.json'
    raw = (folder/Path(key).name).read_bytes()
    if sha256(raw).hexdigest()!=receipt['outputs_sha256'][key]:
        raise ValueError('Changed retrospective comparison')
    archive = json.loads(raw)
    verified = {key:sha256(raw).hexdigest()}
    banks = {}
    for stem,sizes in fixed.SIZES.items():
        path = folder/f'repeat_{stem}_scores.json.gz'
        key = 'results/'+path.name
        verified[key] = archive['verified'][key]
        banks.update(fixed.read(path,verified[key],sizes))
    original = archive['panel']['original_singles']
    if original[-1]!='population' or original!=banks['Newcastle'][1][:119]+['population']:
        raise ValueError('Different original predictors')
    rosters = {'conventional':archive['panel']['conventional_singles'],'original':original[:-1]}
    if [len(v) for v in rosters.values()]!=[39,119]:
        raise ValueError('Changed frozen fields')
    candidate = {site:x[:,names.index('population')] for site,(_,names,x) in banks.items()}
    controls = {}
    if per_marker:
        scores,names,candidates = marker_inputs(folder,banks,original[:-1],archive['panel']['targets'])
    for key,roster in rosters.items():
        if per_marker:
            controls[key] = targetwise(scores,names,candidates,roster)
            continue
        fields = {s:reconstruct(x,names,roster) for s,(_,names,x) in banks.items()}
        controls[key] = compare(fields,candidate,roster)
        del fields
    return dict(retrospective=True,nominee='population',verified=verified,rosters=rosters,
                **({'markers':archive['panel']['targets']} if per_marker else {}),
                sites={k:donors for k,(donors,_,_) in banks.items()},draws=fixed.DRAWS,seed=fixed.SEED,
                details=controls,**summaries(controls))


def save(out,report):
    raw = (json.dumps(report,indent=2,allow_nan=False)+'\n').encode()
    if out.exists() and out.read_bytes()!=raw:
        raise ValueError('Different saved audit')
    if not out.exists():
        out.write_bytes(raw)


if __name__=='__main__':
    folder = Path('results')
    global_fit = run(folder)
    save(folder/'repeat_convex_audit.json',global_fit)
    separate = run(folder,per_marker=True)
    save(folder/'repeat_convex_markers.json',separate)
    rows = list(summary_rows(global_fit['details'],'one_vector',report=global_fit))
    rows.extend(summary_rows(separate['details'],'per_target',report=separate))
    for j,key in enumerate(separate['markers']):
        by_field = {name:{k:r['marker_results'][j] for k,r in sites.items()}
                    for name,sites in separate['details'].items()}
        rows.extend(summary_rows(by_field,key))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    (folder/'repeat_convex_summary.csv').write_text(buffer.getvalue())
