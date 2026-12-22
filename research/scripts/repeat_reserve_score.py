"""Family 211. Compare a frozen population model with every eligible equal-input rival."""
import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np

from scripts.repeat_panel_pair_stress import ADDED, FROZEN, FROZEN_HASH
from scripts.repeat_panel_scores import load_forecast
from scripts.repeat_surface_confirmation import order, ordered_loss
from scripts.repeat_surface_data import TARGETS
from scripts.repeat_surface_evaluate import verify_stage
from scripts.repeat_surface_score import GRID, envelope, median_error, permuted_scores
from scripts.repeat_surface_specialist import conventional
from scripts.repeat_surface_summary import lines


SITES = ('Newcastle','MGB')
NOMINEE = 'population'
CELLS = 768


def compare(scores,methods,draws=65536,detailed=False):
    return envelope(scores,methods,len(methods)-1,draws,seed=211,detailed=detailed,
                    alpha=.05/(211*212),two_sites=True)


def participants(root,site,entries):
    """Use every manifest participant exactly once, with one participant per processing pool."""
    info = json.loads((root/(site+'.json')).read_bytes())
    files = sorted((root/'calibration').glob(site+'-*.npz'))
    keys = [path.stem for path in files]
    if (info['site']!=site or keys!=sorted(info['donors']) or keys!=sorted(entries) or len(keys)<15):
        raise ValueError(f'Incomplete participant roster at {site}')
    pools = [info['donors'][k]['pool'] for k in keys]
    codes = [str(p).strip() for p in pools]
    if any(p.lower() in ('','nan','none') for p in codes) or len(set(codes))!=len(keys):
        raise ValueError(f'Unknown or repeated processing pool at {site}')
    return files,pools


def check_names(names,spec):
    if (len(names)<107 or names[-1]!=NOMINEE or names[37]!='transfer_tabicl'
            or names[:106]!=spec['singles']+ADDED+['consensus']
            or any('+' in k or k.startswith('uk:') for k in names) or len(set(names))!=len(names)):
        raise ValueError('Contest must include all 106 previous entries before new models')


def extend(names,marker_losses,spec):
    """Insert UK mixture scores just before the nominee for every participant and marker."""
    check_names(names,spec)
    methods = order(names)
    lookup = {name:i for i,name in enumerate(methods)}
    pairs = list(spec['second_weight'])
    if len(pairs)!=4655 or len(methods)!=marker_losses.shape[-1]:
        raise ValueError('Unexpected panel or historical weights')
    i,j = np.array([[lookup[name] for name in key.split('+')] for key in pairs]).T
    h = [lookup[key] for key in pairs]
    w = np.array([spec['second_weight'][key] for key in pairs])
    if max(i.max(),j.max())>=97 or not np.all((0<=w)&(w<=1)):
        raise ValueError('Invalid historical pair')
    a,b = marker_losses[...,i],marker_losses[...,j]
    # The midpoint cancels the observation, giving the squared distance between
    # the two CDFs. Roundoff can make this slightly negative at identical CDFs.
    d = 2*(a+b)-4*marker_losses[...,h]
    if not np.isfinite(d).all() or d.min() < -1.e-11:
        raise ValueError('Invalid midpoint loss')
    weighted = (1-w)*a+w*b-w*(1-w)*np.maximum(0.,d)
    expanded = np.concatenate((marker_losses[...,:-1],weighted,marker_losses[...,-1:]),axis=-1)
    return methods[:-1]+['uk:'+key for key in pairs]+[NOMINEE],expanded


def measure(root,files,pools,bank,spec):
    names = bank['methods']
    rng = np.random.default_rng(20261214211)
    markers,medians,shuffles,above = [],[],[],[]
    for path in files:
        ids,cdf = load_forecast(root,path,bank)
        with np.load(root/'outcomes'/path.name) as observed:
            np.testing.assert_array_equal(observed['ids'],ids)
            y = observed['y']
        if (ids.shape!=(CELLS,) or len(set(ids))!=CELLS or y.shape!=(CELLS,7)
                or y.dtype.kind not in 'ui' or y.min()<0):
            raise ValueError('Invalid query cells or measured counts')
        markers.append([ordered_loss(cdf[:,:,j:j+1],y[:,j:j+1]) for j in range(len(TARGETS))])
        medians.append(median_error(cdf,y))
        above.append((y>GRID[-1]).sum(0))
        shuffles.append(permuted_scores(cdf[-1],y,rng))
        del cdf
        print(path.stem,flush=True)
    by_target,medians,shuffled = map(np.asarray,(markers,medians,shuffles))
    unweighted = by_target.mean(1)
    methods,expanded = extend(names,by_target,spec)
    scores = expanded.mean(1)
    unweighted_names = order(names)
    public,reference = conventional(unweighted_names,unweighted,{*names[:38],'cytovi'})
    if len(public)!=781:
        raise ValueError('Public and conventional list changed')
    singles = np.c_[scores[:,:len(names)-1],scores[:,-1]]
    assignment = compare(np.c_[shuffled.mean(1),scores[:,-1]],['random',NOMINEE])
    assignment['permutation_p'] = float((1+(shuffled.mean(0)<=scores[:,-1].mean()).sum())
                                        /(1+shuffled.shape[1]))
    return dict(methods=methods,donors=[path.stem for path in files],pools=pools,
                scores=scores.tolist(),marker_scores=expanded.tolist(),
                median_errors=medians.tolist(),shuffle_scores=shuffled.tolist(),
                grid_overflow=np.asarray(above).tolist(),primary=compare(scores,methods,detailed=True),
                unweighted=compare(unweighted,unweighted_names),single=compare(singles,names),
                conventional=compare(reference,public),median_singles=compare(medians,names,detailed=True),
                by_marker={key:compare(expanded[:,j],methods,8192) for j,key in enumerate(TARGETS)},
                assignment=assignment)


def score(root):
    raw = FROZEN.read_bytes()
    if sha256(raw).hexdigest()!=FROZEN_HASH:
        raise ValueError('Historical UK coefficients changed')
    spec = json.loads(raw)
    issued = verify_stage(root,'issued')
    auth = json.loads((root/'authorized.json').read_bytes())
    if set(auth['banks'])!=set(SITES):
        raise ValueError('Incorrect reserve sites')
    banks,rosters = {},{}
    for site in SITES:
        contents = (root/(site+'_bank.json')).read_bytes()
        if sha256(contents).hexdigest()!=auth['banks'][site]:
            raise ValueError('Unauthorized numerical bank')
        bank = banks[site] = json.loads(contents)
        if bank['nominee']!=NOMINEE:
            raise ValueError('Wrong registered model')
        check_names(bank['methods'],spec)
        rosters[site] = participants(root,site,bank['entries'])
    if banks['Newcastle']['methods']!=banks['MGB']['methods']:
        raise ValueError('Unequal fields')
    return dict(protocol=211,nominee=NOMINEE,grid=GRID.tolist(),markers=list(TARGETS),issued=issued,
                authorization=auth,coefficients_sha256=FROZEN_HASH,
                sites={site:measure(root,*rosters[site],banks[site],spec) for site in SITES})


def summary(report):
    for site in SITES:
        study = report['sites'][site]
        for key in ('primary','unweighted','single','conventional','median_singles','assignment'):
            yield lines(site,NOMINEE,key,study[key])
        for marker in TARGETS:
            yield lines(site,NOMINEE,marker,study['by_marker'][marker])


def save(report,output):
    raw = json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    rows = list(summary(report))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    table = output.with_suffix('').with_suffix('.csv')
    if ((output.exists() and gzip.decompress(output.read_bytes())!=raw)
            or (table.exists() and table.read_text()!=buffer.getvalue())):
        raise ValueError('Existing family 211 results differ')
    if not output.exists():
        output.write_bytes(gzip.compress(raw,mtime=0))
    if not table.exists():
        table.write_text(buffer.getvalue())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('output',type=Path)
    args = cli.parse_args()
    save(score(args.root),args.output)
