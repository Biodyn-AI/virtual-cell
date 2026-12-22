"""Decompose the panel gap versus the observed overall winner, held fixed across markers."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.repeat_surface_score import intervals


def decompose(table,names,markers):
    n,m,d = table.shape
    if len(names)!=d or len(markers)!=m or m<2 or not np.isfinite(table).all():
        raise ValueError('Malformed marker score table')
    best = table.mean((0,1))[:-1].argmin()
    differences = table[:,:,best]-table[:,:,-1]
    draws = np.random.default_rng(210).multinomial(n,np.full(n,1/n),65536)/n
    result = {}
    for j,key in enumerate(markers):
        gap = differences[:,j]
        other = np.delete(differences,j,axis=1).mean(1)
        result[key] = dict(gain=float(gap.mean()),donors_improved=int(np.sum(gap>0)),
                           other_markers_gain=float(other.mean()),
                           other_markers_uncertainty=intervals(draws@other,two_sites=True),
                           **intervals(draws@gap,two_sites=True))
    return dict(winner=names[best],gain=float(differences.mean()),markers=result)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('primary',type=Path)
    cli.add_argument('output',type=Path)
    args = cli.parse_args()
    raw = args.primary.read_bytes()
    source = json.loads(gzip.decompress(raw))
    record = dict(primary_sha256=sha256(raw).hexdigest(),exploratory=True,sites={})
    for key,site in source['sites'].items():
        gap = decompose(np.asarray(site['marker_scores']),site['methods'],source['markers'])
        assert gap['winner']==site['primary']['winner']
        np.testing.assert_allclose(gap['gain'],site['primary']['gain'],rtol=0.,atol=1.e-12)
        record['sites'][key] = gap
    if args.output.exists():
        assert json.loads(args.output.read_bytes())==record
    else:
        args.output.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
