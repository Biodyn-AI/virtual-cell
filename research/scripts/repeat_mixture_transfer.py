"""Apply the precomputed family 216 weights after replay of each parent comparison."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts import repeat_convex_audit as convex
from scripts.repeat_minimax import TASKS, costs, assessment
from scripts.repeat_sparse_score import CONVENTIONAL

COUNTS = {213:61,214:70,215:75}


def apply(scores,methods,spec,draws=65536):
    if methods[-1] in spec['names'] or 'mean' in methods or 'minimax' in methods:
        raise ValueError('The nominee cannot enter a rival')
    gram = convex.reconstruct(scores,methods,spec['names'])
    extra = costs(gram,spec['deploy'])
    return dict(mixtures=extra.tolist(),**assessment(scores,methods,extra,draws,held=True))


def paired_studies(blocks,methods,public,all_rivals,draws=65536):
    stored = {}
    targets = {s:v[:,:,-1] for s,v in blocks.items()}
    for scope in ('one_vector','per_target'):
        details = {}
        for label,roster in [('conventional',public),('original',all_rivals)]:
            if scope=='per_target':
                field = convex.targetwise(blocks,methods,targets,roster)
            else:
                matrices = {s:convex.reconstruct(v.mean(1),methods,roster) for s,v in blocks.items()}
                field = convex.compare(matrices,{s:x.mean(1) for s,x in targets.items()},roster)
            details[label] = field
        stats = convex.summaries(details,draws)
        stored[scope] = {**stats['lower'],'upper':stats['upper'],'details':details}
    return stored


def run(root,archive):
    replay = json.loads((root/'replay.json').read_bytes())
    raw = archive.read_bytes()
    if replay['score_sha256']!=sha256(raw).hexdigest():
        raise ValueError('Parent score was not independently replayed')
    report = json.loads(gzip.decompress(raw))
    protocol = report['protocol']
    label,count = TASKS[protocol]
    if (replay['protocol']!=protocol or replay['nominee']!=label or report['nominee']!=label
            or set(report['sites'])!=set(replay['sites']) or len(report['sites'])!=2):
        raise ValueError('Different parent study')
    fit = Path('results/repeat_minimax_fit.json')
    bound = json.loads(Path('results/repeat_minimax_recovery.json').read_bytes())
    if sha256(fit.read_bytes()).hexdigest()!=bound['outputs_sha256'][str(fit)]:
        raise ValueError('Weights changed after registration')
    spec = json.loads(fit.read_bytes())[str(protocol)]
    if len(spec['names'])!=count:
        raise ValueError('Wrong number of historical methods')
    n = COUNTS[protocol]
    matrix,sites = {},{}
    methods = next(iter(report['sites'].values()))['methods']
    for site,row in report['sites'].items():
        if (row['methods']!=methods or methods[-1]!=label or tuple(methods[:39])!=CONVENTIONAL
                or len(methods)!=n+3*n*(n-1)//2+1 or any('+' in m for m in methods[:n])):
            raise ValueError('Inconsistent comparison roster')
        matrix[site] = np.asarray(row['marker_scores'])
        if matrix[site].shape!=(len(row['donors']),6,len(methods)):
            raise ValueError('Different target layout')
        scores = matrix[site].mean(1)
        np.testing.assert_allclose(scores,row['scores'],rtol=0.,atol=2.e-14)
        sites[site] = apply(scores,methods,spec)
        if sites[site]['prior_vs_expanded']['gain']>row['primary']['gain']+1.e-12:
            raise ArithmeticError('Adding rivals cannot improve the original margin')
    diagnostics = paired_studies(matrix,methods,list(CONVENTIONAL),methods[:n])
    return dict(protocol=216,parent=protocol,parent_scores_sha256=replay['score_sha256'],
                sites=sites,hindsight=diagnostics)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('parent_scores',type=Path)
    cli.add_argument('output',type=Path)
    args = cli.parse_args()
    output = run(args.root,args.parent_scores)
    blob = gzip.compress(json.dumps(output,allow_nan=False).encode(),mtime=0)
    if not args.output.exists():
        args.output.write_bytes(blob)
    if args.output.read_bytes()!=blob:
        raise ValueError('Prior saved audit differs')
