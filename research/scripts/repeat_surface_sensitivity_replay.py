"""Audit the supplemental Oxford and Cambridge comparisons with 4,278 rival forecasts."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.repeat_surface_confirmation_replay import GRID, NOMINEE, columns, verify
from scripts.repeat_surface_replay import PUBLIC, check


WEIGHTS = Path(__file__).resolve().parents[1]/'results/repeat_surface_confirmation_sensitivity_weights.json'


def method_order(names,extra):
    if len(names)!=65 or names[-1]!=NOMINEE or len(extra)!=28:
        raise ValueError('Expected the original nominee, 64 primary rivals and 28 extra methods')
    methods = columns([*names[:-1],*extra,NOMINEE])
    if len(set(methods))!=4279:
        raise ValueError('Unexpected repeated method or pair')
    return methods


def pooled(cdf,y,grid):
    """Expand the integrated square using raw CDF moments, without constructing mixtures."""
    width = np.diff(np.log1p(grid))
    m = len(cdf)
    second = np.zeros((m,m))
    cross = np.zeros(m)
    constant = 0.
    # Work one marker at a time. This bounds scratch space independently of the
    # number of donors and avoids the primary scorer's error-vector products.
    for k,target in enumerate(y.T):
        f = cdf[:,:,k,:].astype(float).reshape(m,-1)
        weighted = (f.reshape(m,len(target),-1)*width).reshape(m,-1)
        observed = target[:,None] <= grid[:-1]
        constant += (observed @ width).sum()
        cross += weighted @ observed.ravel()
        second += weighted @ f.T
    squares = second.diagonal()
    single = squares - 2*cross + constant
    i,j = np.triu_indices(m-1,1)
    pairs = (squares[i]+squares[j]+2*second[i,j])/4 - cross[i] - cross[j] + constant
    return np.r_[single[:-1],pairs,single[-1]]/y.size


def verify_fits(names,forecasts,query,weights,extra):
    """Regenerate each supplemental column from its fixed coefficients, without labels."""
    from scripts.repeat_surface_fusion import predict
    inputs = dict(zip(names,forecasts))
    for (name,coefficients),saved in zip(weights.items(),extra,strict=True):
        expected = predict(inputs,query,coefficients).astype('float32')
        np.testing.assert_array_equal(expected,saved,strict=True,err_msg=name)


def donor(root,key,bank,weights,regenerate):
    filename = key+'.npz'
    with np.load(root/'outcomes'/filename) as z:
        ids,y = z['ids'],z['y']
    if (ids.shape!=(768,) or len(set(ids))!=768 or y.shape!=(768,7)
            or not np.isfinite(y).all() or y.min()<0):
        raise ValueError(f'Bad saved outcome for {key}')
    names,blocks,sources = [],[],set()
    for group in ('traditional',*('public/'+k for k in PUBLIC),'neural','confirmation'):
        with np.load(root/group/filename) as z:
            np.testing.assert_array_equal(z['ids'],ids)
            sources.add(z['source'].item())
            labels = z['names'].tolist() if 'names' in z else [group.split('/')[-1]]
            block = z['cdf']
            block = block[None] if block.ndim==3 else block
            if block.shape!=(len(labels),768,7,len(GRID)-1):
                raise ValueError(f'Bad prediction shape in {group}/{key}')
            names.extend(labels)
            blocks.append(block)
    primary = np.ascontiguousarray(np.concatenate(blocks))
    del blocks
    if (names!=bank['methods'] or len(sources)!=1
            or hashlib.sha256(primary).hexdigest()!=bank['entries'][key]):
        raise ValueError(f'Forecast seal mismatch for {key}')
    with np.load(root/'sensitivity'/filename) as z:
        np.testing.assert_array_equal(z['ids'],ids)
        if z['source'].item()!=bank['entries'][key]:
            raise ValueError(f'Supplemental input seal mismatch for {key}')
        if z['names'].tolist()!=list(weights):
            raise ValueError(f'Unexpected supplemental column names for {key}')
        extra = z['cdf']
    if (extra.shape!=(28,768,7,len(GRID)-1) or extra.dtype!=np.float32
            or not (extra.min()>=0 and extra.max()<=1 and np.diff(extra).min()>=0)):
        raise ValueError(f'Invalid supplemental CDFs for {key}')
    if regenerate:
        path = root/'calibration'/filename
        if hashlib.sha256(path.read_bytes()).hexdigest() not in sources:
            raise ValueError(f'Calibration digest mismatch for {key}')
        with np.load(path) as z:
            np.testing.assert_array_equal(z['ids'],ids)
            verify_fits(names,primary,z['query'],weights,extra)
    combined = np.concatenate((primary[:-1],extra,primary[-1:]))
    del primary,extra
    return pooled(combined,y,GRID)


def replay(root,report,weight_path=WEIGHTS):
    raw = weight_path.read_bytes()
    weights = json.loads(raw)
    if report['protocol']!=208 or set(report['sites'])!={'Oxford','Cambridge'} or report['nominee']!=NOMINEE:
        raise ValueError('Unexpected sites or nominee')
    results = {}
    for site,summary in report['sites'].items():
        payload = (root/(site+'_bank.json')).read_bytes()
        bank = json.loads(payload)
        keys = sorted(bank['entries'])
        methods = method_order(bank['methods'],list(weights))
        if (bank['nominee']!=NOMINEE or keys!=summary['donors'] or methods!=summary['methods']
                or not all(k.startswith(site+'-') for k in keys)):
            raise ValueError(f'Unexpected registration at {site}')
        scores = []
        for i,key in enumerate(keys):
            scores.append(donor(root,key,bank,weights,i==0))
            if (i+1)%10==0:
                print(site,i+1,'donors replayed',flush=True)
        scores = np.asarray(scores)
        check(dict(scores=scores),summary)
        record = summary['primary']
        primary = verify(scores,methods,record,detailed=True)
        results[site] = dict(primary=primary, regenerated_donor=keys[0], regenerated_methods=len(weights),
                             max_absolute_error=float(np.abs(scores-summary['scores']).max()),
                             bank_sha256=hashlib.sha256(payload).hexdigest())
    return dict(nominee=NOMINEE,sites=results,weights_sha256=hashlib.sha256(raw).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('score_gz',type=Path)
    cli.add_argument('report_json',type=Path)
    args = cli.parse_args()
    payload = args.score_gz.read_bytes()
    audit = replay(args.root,json.loads(gzip.decompress(payload)))
    audit['score_sha256'] = hashlib.sha256(payload).hexdigest()
    args.report_json.write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
    print(args.report_json,'verified both sites')
