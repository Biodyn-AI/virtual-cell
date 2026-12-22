"""Study 851. Match an alternate processing using expression profiles alone."""
from collections import Counter
import csv
import gzip

import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts import systems_polysome_release as source
from scripts.systems_serum_reader import BASE, REPO, receipt, require

ROOT = BASE / '2026-12-19-systems-polysome-library-check'
COUNTS = BASE / '2026-12-19-systems-polysome-external/acquisition/cache/stress/NCI/body.bin'
PLAN = '5830d963da4c822e32c7d39672c67bb05019d6971739b9fa0f8b556aca9126f1'


def match(counts, authors):
    def residual(a):
        v = np.log2(1+a)
        v -= np.median(v, axis=1, keepdims=True)
        return v-v.mean(0)
    n = len(counts)
    similarity = np.corrcoef(residual(counts), residual(authors))[:n, n:]
    idx, match_id = linear_sum_assignment(similarity, maximize=True)
    return match_id, similarity.argmax(1), similarity[idx, match_id]


def contrasts(libraries, q):
    scale = 1. if q is None else q*np.median(libraries, axis=2, keepdims=True)
    t0,t1,p0,p1 = np.log2(1+libraries/scale)
    return t1-t0, np.stack([np.delete(p1-p0,i,axis=0).mean(0) for i in range(len(t0))])


def correlations(x, y, chrom):
    order = np.unique(chrom)
    w = np.random.default_rng(851).multinomial(len(order), np.full(len(order),1/len(order)), size=16384)
    weights = np.vstack((np.ones(len(order)),w))
    def sums(values):
        return weights @ np.array([values[:,chrom == c].sum(1) for c in order])
    n = sums(np.ones_like(x))
    sx, sy = sums(x), sums(y)
    rho = (n*sums(x*y) - sx*sy) / np.sqrt((n*sums(x*x)-sx*sx)*(n*sums(y*y)-sy*sy))
    both = np.column_stack((rho, rho.mean(1)))
    return np.vstack((both[0], np.quantile(both[1:], [.00625,.99375], axis=0))).T.tolist()


def sources():
    records = receipt(ROOT/'aliases.json','4fe4fd864e921d5046cf417aec58797b2eb319c11920f3d04e8f16167fe5e4b7')['records']
    require(source.sha(ROOT/'runs.tsv') == '56451d6b86cb5f76ee371918c9f3819b3b6489e0d83ce325aa969418166e2419',
            'Run information')
    with (ROOT/'runs.tsv').open() as f:
        runs = {r['run_accession']:r for r in csv.DictReader(f, delimiter='\t')}
    samples = {}
    for rec in records:
        name = rec['gsm']
        run = runs[rec['run']]
        require(run['sample_accession'] == rec['biosample'] and run['experiment_accession'] == rec['experiment']
                and rec['exp_name'] == name and rec['run_name'] == name+'_r1', 'Run identity')
        samples[name] = run
    require(len(samples) == len(runs) == 24, 'Expected 24 samples')
    return samples


def observations():
    author = ROOT/'authors.txt.gz'
    require(source.sha(author) == 'a2ef0ea3aa1b1209c9a3d5e0645798fc896c9b6bc3141f59909efb4067a04f85'
            and source.sha(COUNTS) == '6cc72aebbf08670fb424c134fe75556a10b9e20bbd777e7e518e9fa0bba302f0',
            'Different processing inputs')
    ref = source.roster.reference()
    with gzip.open(author,'rt') as f:
        rows = csv.reader(f, delimiter='\t')
        genes = next(rows)[1:]
        names, values = [], []
        for name,*row in rows:
            names.append(name)
            values.append([float(s) if s != 'NA' else np.nan for s in row])
    count = Counter(genes)
    mapping = {name:i for i,name in enumerate(genes) if count[name] == 1}
    with gzip.open(COUNTS,'rt') as f:
        rows = csv.reader(f, delimiter='\t')
        labels = next(rows)[1:]
        raw = {}
        for identifier,*row in rows:
            if identifier in ref.entrez:
                j = ref.entrez[identifier]
                require(j not in raw,'Ambiguous Gene ID')
                raw[j] = list(map(float, row))
    require(labels == ['GSM'+str(i) for i in range(2480998,2481021)]
            and len(names) == len(set(names)) == 24, 'Changed samples')
    idx = np.array([i for i in sorted(raw) if ref.genes[i] in mapping])
    ncbi = np.array([raw[i] for i in idx]).T
    authors = np.array(values)[:,[mapping[ref.genes[i]] for i in idx]]
    keep = (ncbi>0).all(0) & np.isfinite(authors).all(0) & (authors>=0).all(0)
    require(keep.sum() >= 3000, 'Insufficient complete genes')
    return labels,names,ncbi[:,keep],authors[:,keep],np.array(ref.chromosome)[idx[keep]]


def run():
    require(source.sha(REPO/'docs/repeat_systems_polysome_library_plan.md') == PLAN,'Changed plan')
    metadata = sources()
    labels,names,ncbi,authors,chrom = observations()
    parity = np.isin(chrom, [str(i) for i in range(2,23,2)] + ['X','MT'])
    assigned, nearest, scores = [], [], []
    for mask in (np.ones(len(chrom),bool),parity,~parity):
        allocation, best, rho = match(ncbi[:,mask],authors[:,mask])
        assigned.append(allocation)
        nearest.append(best)
        scores.append(rho)
    ids = assigned[0]
    consistent = (np.all(np.array(assigned+nearest) == ids,axis=0) & (np.min(scores,axis=0) >= .5))
    pairs = {key:dict(author=names[ids[i]], consistent=bool(consistent[i]),
                      assignments=[names[x[i]] for x in assigned], scores=np.array(scores)[:,i].tolist(),
                      nearest=[names[x[i]] for x in nearest], metadata=metadata[key])
             for i,key in enumerate(labels)}
    out = dict(genes=len(chrom), pairs=pairs, unassigned=sorted(set(names)-{names[i] for i in ids}),
               comparisons={}, plan=PLAN)
    cols = np.array([np.arange(i,i+5) for i in (0,6,12,18)])
    for name,x in [('ncbi',ncbi),('author',authors[ids])]:
        for q in (None,.1,1.):
            out['comparisons'][name+str(q)] = correlations(*contrasts(x[cols],q),chrom)
    return out


if __name__ == '__main__':
    print(source.save(ROOT/'alignment.json',run()))
