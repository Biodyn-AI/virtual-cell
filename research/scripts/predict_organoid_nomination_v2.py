"""Nominate less-common organoid dependencies using trained local and conventional reference data."""
import argparse
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from scipy.special import expit, logit


def source_transfer(expression, observed, query):
    """Transfer historical continuous and binary responses, using fixed source-only scales."""
    if expression.shape != observed.shape or expression.shape[1] != query.shape[1]:
        raise ValueError('Expected aligned expression and gene-effect axes')
    if not all(np.isfinite(a).all() for a in (expression, observed, query)):
        raise ValueError('Missing source or query value')
    rows, genes = observed.shape
    mean = np.mean(observed, axis=0)
    hit = (observed < -.5).astype('f4')
    frequency = hit.mean(0)
    center = expression.mean(0)
    scale = expression.std(0)
    use = scale > .1
    source = np.clip((expression[:,use]-center[use])/scale[use], -6, 6).astype('f4')
    target = np.clip((query[:,use]-center[use])/scale[use], -6, 6).astype('f4')
    gram = source@source.T / use.sum()
    gram.flat[::rows+1] += 4
    # Solve once in sample space, then transfer both outcome types on the same weights.
    weights = solve(gram, source@target.T/use.sum(), assume_a='pos').T
    scores = np.empty((len(query), genes, 6), dtype='f4')
    scores[:,:,0] = weights@(observed-mean)
    scores[:,:,1] = weights@(hit-frequency)
    scores[:,:,4] = mean
    scores[:,:,5] = logit((hit.sum(0)+.5)/(rows+1))
    # Conditional cis effects use separate source quantiles for each gene. Empty bins
    # get the source mean, including genes with zero or repeated RNA measurements.
    for start in range(0, genes, 512):
        cols = slice(start,min(start+512,genes))
        thresholds = np.quantile(expression[:,cols], np.arange(1,10)/10, axis=0)
        bins = sum((expression[:,cols] > t).astype('i1') for t in thresholds)
        test = sum((query[:,cols] > t).astype('i1') for t in thresholds)
        for k in range(10):
            match = bins == k
            n = match.sum(0) + 10
            dmean = (match*(observed[:,cols]-mean[cols])).sum(0)/n
            devent = (match*(hit[:,cols]-frequency[cols])).sum(0)/n
            mask = test == k
            np.copyto(scores[:,cols,2], np.broadcast_to(dmean,test.shape), where=mask)
            np.copyto(scores[:,cols,3], np.broadcast_to(devent,test.shape), where=mask)
    return scores


def predict(parameters, external, static=False):
    if static:
        external = np.broadcast_to(parameters['external_mean'], external.shape)
    return expit(parameters['intercept'] + parameters['local']@parameters['weights'][:5]
                 + external@parameters['weights'][5:]).astype('f4')


def top(score, genes, budget=100):
    if score.shape[1]<budget or not np.isfinite(score).all():
        raise ValueError('Insufficient finite ranks for the nomination budget')
    # Partition first. Only the exact boundary needs its ties resolved alphabetically.
    result=[]
    for row in score:
        boundary=np.partition(row,-budget)[-budget]
        greater=np.flatnonzero(row>boundary);equal=np.flatnonzero(row==boundary)
        selection=np.r_[greater,equal[np.argsort(genes[equal])[:budget-len(greater)]]]
        result.append(selection[np.lexsort((genes[selection],-row[selection]))])
    return np.array(result)


def read_query(query, required):
    genes=query['genes']; axis={str(g):i for i,g in enumerate(genes)}; tpm=np.asarray(query['tpm'])
    if len(axis)!=len(genes) or tpm.ndim!=2 or tpm.shape[1]!=len(genes) or not len(tpm):
        raise ValueError('Provide a nonempty sample-by-gene TPM matrix and unique gene symbols')
    if not np.isfinite(tpm).all() or (tpm<0).any():raise ValueError('Expected finite nonnegative unlogged TPM')
    missing=sorted(set(required)-axis.keys())
    if missing:raise ValueError('Missing required RNA features: '+', '.join(missing[:8]))
    ids=np.asarray(query.get('ids',np.arange(len(tpm)).astype(str)))
    if ids.shape!=(len(tpm),) or len(set(ids))!=len(ids):raise ValueError('Invalid or repeated donor IDs')
    return ids,np.log2(1+tpm[:,[axis[g] for g in required]].astype(float)).astype('f4')


def run(folder,query,destination,lab,cap,budget):
    with np.load(folder/'reference.npz') as b,np.load(query) as q,np.load(folder/(lab+'_parameters.npz')) as parameters:
        genes=b['genes'];np.testing.assert_array_equal(genes,parameters['genes'])
        eligible=b['frequency']<=cap/100;targets=genes[eligible]
        if not 0<budget<=len(targets):raise ValueError('Nomination budget outside the eligible panel')
        ids,expression=read_query(q,b['rna'])
        ext=source_transfer(b['x'],b['y'],expression)[:,b['targets']]
        score=predict(parameters,ext)[:,eligible];ranks=top(score,targets,budget)
        np.savez_compressed(destination,ids=ids,genes=targets,probabilities=score,top_genes=targets[ranks],
                            top_probability=np.take_along_axis(score,ranks,axis=1),cap=cap,budget=budget,lab=lab)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('folder','query','destination'):cli.add_argument(key,type=Path)
    cli.add_argument('--lab',choices=['broad','sanger'],default='broad')
    cli.add_argument('--cap',choices=[10,25,50],type=int,default=25)
    cli.add_argument('--budget',type=int,default=100)
    options=cli.parse_args();run(**vars(options))
