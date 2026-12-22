"""Verify every family 210 UK-weighted score directly from signed CDFs and donor outcomes."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.repeat_panel_replay import GRID, SIZES, banks, columns, verify


WEIGHTS = Path(__file__).resolve().parents[1]/'results/repeat_panel_pair_coefficients.json'
WEIGHT_HASH = '769fc0c8345cd4f67a0b211e8c47b42bfb777443b7637e550b912dbca7439d22'
CELLS = 768
DRAWS = 65536


def mixtures(names,weights):
    """Build the complete convex combination matrix, with consensus last and unblended."""
    eligible = {name:i for i,name in enumerate(names[:-1])}
    primary = columns(names)
    labels = primary[:-1]+['uk:'+key for key in weights]+primary[-1:]
    if len(set(labels))!=len(labels) or names[-1]!='consensus':
        raise ValueError('Duplicated or unregistered method')
    matrix = np.zeros((len(labels),len(names)))
    k = len(eligible)
    matrix[:k,:k] = np.eye(k)
    for i,key in enumerate(labels[k:-1],start=k):
        pair = key.removeprefix('uk:')
        a,b = pair.split('+')
        w = weights[pair] if key.startswith('uk:') else .5
        if not (a in eligible and b in eligible and eligible[a]<eligible[b] and 0<=w<=1):
            raise ValueError('Invalid mixture or nominee leakage')
        matrix[i,eligible[a]],matrix[i,eligible[b]] = 1-w,w
    matrix[-1,-1] = 1.
    return labels,matrix


def integrate(cdf,y,matrix,grid):
    """Evaluate every convex mixture via blocked CDF products, without midpoint losses."""
    width = np.sqrt(np.diff(np.log1p(grid)))
    moment = np.zeros((len(cdf),len(cdf)))
    for start in range(0,len(y),48):
        part = slice(start,start+48)
        f = cdf[:,part].astype(float)
        # Truth is binary. The absolute errors all have the same sign before
        # taking absolute values, so they mix linearly with the forecast weights.
        residual = np.where(y[part,...,None]<=grid[:-1],1.-f,f)
        residual *= width
        block = residual.reshape(len(f),-1)
        moment += block@block.T
    return np.einsum('ij,ij->i',matrix@moment,matrix)/y.size


def donor(root,key,bank,matrix):
    filename = key+'.npz'
    source = root/'calibration'/filename
    with np.load(source) as sample:
        ids,reference = sample['ids'],sample['reference_ids']
    if ids.shape!=(CELLS,) or reference.shape!=(128,) or len(set(ids)|set(reference))!=CELLS+128:
        raise ValueError('Invalid calibration identifiers')
    with np.load(root/'final'/filename) as saved:
        if (saved['source'].item()!=sha256(source.read_bytes()).hexdigest()
                or saved['names'].tolist()!=bank['methods'] or not np.array_equal(ids,saved['ids'])):
            raise ValueError('Unmatched calibration and forecasts')
        cdf = np.ascontiguousarray(saved['cdf'])
    if (cdf.shape!=(len(bank['methods']),CELLS,7,64) or cdf.dtype!=np.float32
            or sha256(cdf).hexdigest()!=bank['entries'][key]
            or not (cdf.min()>=0 and cdf.max()<=1 and np.diff(cdf).min()>=-1.e-5)):
        raise ValueError('Invalid sealed CDFs')
    with np.load(root/'outcomes'/filename) as observed:
        y = observed['y']
        if (not np.array_equal(ids,observed['ids']) or y.shape!=(CELLS,7)
                or y.dtype.kind not in 'ui' or y.min()<0):
            raise ValueError('Unmatched outcomes')
    return integrate(cdf,y,matrix,GRID)


def replay(root,primary_path,stress_path,weights_path=WEIGHTS):
    raw = weights_path.read_bytes()
    if sha256(raw).hexdigest()!=WEIGHT_HASH:
        raise ValueError('Unrecognized frozen UK weights')
    spec = json.loads(raw)
    initial,stress = primary_path.read_bytes(),stress_path.read_bytes()
    primary,extra = (json.loads(gzip.decompress(blob)) for blob in (initial,stress))
    if (extra['primary_sha256']!=sha256(initial).hexdigest() or extra['coefficients_sha256']!=WEIGHT_HASH
            or primary['grid']!=GRID.tolist() or any(record['protocol']!=210 or record['nominee']!='consensus'
            or set(record['sites'])!=set(SIZES) for record in (primary,extra))):
        raise ValueError('Unmatched family 210 reports')
    registered = banks(root)
    names = registered['NIH']['methods']
    labels,matrix = mixtures(names,spec['second_weight'])
    if len(names)!=106 or names[:97]!=spec['singles'] or len(labels)!=10221:
        raise ValueError('Incorrect comparator set')
    checked = {}
    for site,n in SIZES.items():
        bank = registered[site]
        old,new = primary['sites'][site],extra['sites'][site]
        keys = sorted(bank['entries'])
        if (len(keys)!=n or old['donors']!=keys or new['donors']!=keys
                or any(not key.startswith(site+'-') for key in keys)
                or old['methods']!=columns(names) or new['added']!=labels[5565:-1]
                or np.shape(old['scores'])!=(n,5566) or np.shape(new['additional_scores'])!=(n,4655)
                or len(new['expanded'].get('every_fixed_rival',{}))!=10220):
            raise ValueError(f'Unexpected scores, donors or method order at {site}')
        scores = np.stack([donor(root,key,bank,matrix) for key in keys])
        base = np.c_[scores[:,:5565],scores[:,-1]]
        weighted = scores[:,5565:-1]
        np.testing.assert_allclose(base,old['scores'],atol=1.e-11,rtol=0.)
        np.testing.assert_allclose(weighted,new['additional_scores'],atol=1.e-11,rtol=0.)
        # The independent panel replay resamples rival-minus-consensus margins
        # and verifies every fixed contrast, the reselected intervals and rank.
        stats = verify(scores,labels,new['expanded'],DRAWS)
        checked[site] = dict(expanded=stats,max_primary_error=float(np.max(np.abs(base-old['scores']))),
                             max_weighted_error=float(np.max(np.abs(weighted-new['additional_scores']))),
                             verified_weighted_scores=int(weighted.size))
        print(site,'verified all 10,220 contrasts',flush=True)
    return dict(protocol=210,nominee='consensus',sites=checked,coefficients_sha256=WEIGHT_HASH,
                primary_sha256=sha256(initial).hexdigest(),stress_sha256=sha256(stress).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('primary_gz',type=Path)
    cli.add_argument('stress_gz',type=Path)
    cli.add_argument('report_json',type=Path)
    cli.add_argument('--weights',type=Path,default=WEIGHTS)
    args = cli.parse_args()
    report = replay(args.root,args.primary_gz,args.stress_gz,args.weights)
    output = json.dumps(report,indent=2,allow_nan=False)+'\n'
    if args.report_json.exists() and args.report_json.read_text()!=output:
        raise ValueError('Existing verification report differs')
    args.report_json.write_text(output)
