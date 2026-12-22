"""Retrospective donor-wise minima of two frozen fields of antibody predictors."""
from array import array
import gzip
from hashlib import file_digest,sha256
from itertools import combinations
import json
from pathlib import Path

import ijson
import numpy as np


SEED = 211
DRAWS = 65536
SIZES = {'reserve':{'Newcastle':54,'MGB':92},'acquisition':{'Chongqing':40,'HCC':15,'HCC_all':23}}


def read(path,digest,sizes):
    """Stream signed aggregates, discarding the much larger per-marker and bootstrap tables."""
    with path.open('rb') as stream:
        if file_digest(stream,'sha256').hexdigest()!=digest:
            raise ValueError(f'Changed aggregate {path.name}')
    banks = {site:([],[],array('d')) for site in sizes}
    append = {f'sites.{site}.{key}':values.append for site,bank in banks.items()
              for key,values in zip(('donors.item','methods.item','scores.item.item'),bank)}
    with gzip.open(path,'rb') as stream:
        for key,_,value in ijson.parse(stream,use_float=True):
            if key in append:
                append[key](value)
    for site,(donors,names,values) in banks.items():
        n = sizes[site]
        if len(donors)!=n or donors!=sorted(set(donors)) or len(names)!=len(set(names)):
            raise ValueError(f'Changed donor or method order at {site}')
        loss = np.frombuffer(values,dtype=np.float64).reshape(n,len(names))
        if not np.isfinite(loss).all() or loss.min()<=0:
            raise ValueError(f'Invalid loss at {site}')
        banks[site] = donors,names,loss
    return banks


def oracle(loss,names,groups):
    """Minimize each participant's average loss, never individual cells or markers."""
    index = {name:i for i,name in enumerate(names)}
    columns = [loss[:,index['population']]]
    for field in ('conventional','original'):
        rivals = groups[field]
        if any(m not in index or 'population' in m.removeprefix('uk:').split('+') for m in rivals):
            raise ValueError('Missing rival or blend containing population')
        columns.append(loss[:,[index[m] for m in rivals]].min(axis=1))
    return np.column_stack(columns)


def summarize(paired,draws=DRAWS):
    """Resample donors together for all methods, retaining fixed cohort sizes when pooled."""
    rng = np.random.default_rng(SEED)
    def comparison(rows,sums):
        summary = {'donors':len(rows),'population_loss':float(rows[:,0].mean())}
        for j,label in enumerate(('conventional','original'),1):
            candidate,rival = rows[:,0],rows[:,j]
            margins = (sums[:,j]-sums[:,0])/len(rows)
            relative = 100*(1-sums[:,0]/sums[:,j])
            stats = dict(wins=int(sum(candidate<rival)),ties=int(sum(candidate==rival)),
                         oracle_loss=float(rival.mean()),gain=float((rival-candidate).mean()),
                         percent=float(100*(1-candidate.sum()/rival.sum())),
                         smallest_donor_percent=float(100*(1-candidate/rival).min()))
            for suffix,q in [('95',.025),('97_5',.0125),('99_375',.003125)]:
                stats['interval'+suffix] = np.quantile(margins,[q,1-q]).tolist()
                stats['percent'+suffix] = np.quantile(relative,[q,1-q]).tolist()
            summary[label] = stats
        return summary

    summaries,primary = {},[]
    pooled = np.zeros((draws,3))
    for site,rows in paired.items():
        n = len(rows)
        sums = np.empty_like(pooled)
        for start in range(0,draws,4096):
            block = sums[start:start+4096]
            block[:] = rng.multinomial(n,[1/n]*n,size=len(block)) @ rows
        summaries[site] = comparison(rows,sums)
        if site!='HCC_all':
            primary.append(rows)
            pooled += sums
    summaries['primary_pooled'] = comparison(np.vstack(primary),pooled)
    return summaries


def audit(folder):
    receipt = json.loads((folder/'repeat_population_retrospective_recovery.json').read_bytes())
    key = 'results/repeat_population_retrospective.json'
    raw = (folder/Path(key).name).read_bytes()
    if sha256(raw).hexdigest()!=receipt['outputs_sha256'][key]:
        raise ValueError('Different archived comparison')
    archived = json.loads(raw)
    banks,hashes = {},{key:sha256(raw).hexdigest()}
    for stem,sizes in SIZES.items():
        path = folder/f'repeat_{stem}_scores.json.gz'
        key = 'results/'+path.name
        hashes[key] = archived['verified'][key]
        banks.update(read(path,hashes[key],sizes))

    trial,methods,loss = banks['HCC']
    full,all_methods,all_loss = banks['HCC_all']
    if methods!=all_methods or not np.array_equal(loss,all_loss[[full.index(x) for x in trial]]):
        raise ValueError('Overlapping UCSF scores differ')
    panel = archived['panel']
    public = panel['conventional_singles']
    groups = {'conventional':public+[a+'+'+b for a,b in combinations(public,2)],
              'original':banks['Newcastle'][1][:-1]}
    sizes = {k:len(v) for k,v in groups.items()}
    for field,rivals in groups.items():
        digest = sha256(('\n'.join(rivals+['population'])+'\n').encode()).hexdigest()
        if digest!=panel['order_sha256'][field] or sizes[field] != {'original':11795,'conventional':780}[field]:
            raise ValueError('Unexpected frozen roster')
    paired = {site:oracle(loss,names,groups) for site,(_,names,loss) in banks.items()}
    return dict(retrospective=True,nominee='population',draws=DRAWS,seed=SEED,verified=hashes,
                rivals=sizes,primary_sites=[s for s in banks if s!='HCC_all'],
                overlapping_sensitivity='HCC_all',summaries=summarize(paired))


if __name__ == '__main__':
    folder = Path('results')
    report = audit(folder)
    (folder/'repeat_oracle_audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
