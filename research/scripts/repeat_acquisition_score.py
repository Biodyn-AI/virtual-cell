"""Family 212. Score two primary acquisitions and the overlapping all-HCC sensitivity."""
import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np

from scripts import repeat_reserve_score as reserve
from scripts.repeat_surface_data import TARGETS
from scripts.repeat_surface_score import GRID


PRIMARY = ('Chongqing','HCC')
SECONDARY = ('HCC_all',)
NOMINEE = 'antibody'
POPULATION = ['stable_5','stable_bag_5','spectrum_5','spectrum_bag_5','large_mean_5',
              'stable','stable_bag','spectrum','spectrum_bag','context','short_context',
              'large_mean','starting_mean','population']


def compare(scores,methods,draws=65536,detailed=False):
    return reserve.envelope(scores,methods,len(methods)-1,draws,seed=212,detailed=detailed,
                            alpha=.05/(212*213),two_sites=True)


def check_names(names,spec):
    reserve.check_names(names[:120],spec)
    if (len(names)<121 or names[106:120]!=POPULATION or names[-1]!=NOMINEE
            or len(set(names))!=len(names) or any('+' in k or k.startswith('uk:') for k in names)):
        raise ValueError('Expected the 120 historical methods, new rivals and antibody')


def participants(root,site,entries):
    files,pools = reserve.participants(root,site,entries)
    indices = list(range(len(files)))
    if site=='Chongqing':
        return files,pools,{site:indices}
    if site!='HCC':
        raise ValueError('Unexpected acquisition')
    donors = json.loads((root/'HCC.json').read_bytes())['donors']
    trial = [donors[path.stem].get('trial') for path in files]
    if not all(isinstance(flag,bool) for flag in trial) or sum(trial)<2:
        raise ValueError('Need explicit trial flags and at least two HCC trial participants')
    return files,pools,{'HCC':[i for i in indices if trial[i]],'HCC_all':indices}


def read_panel(root,path,bank):
    ids,cdf = reserve.load_forecast(root,path,bank)
    with np.load(root/'outcomes'/path.name) as observed:
        np.testing.assert_array_equal(observed['ids'],ids)
        y = observed['y']
    if (ids.shape!=(reserve.CELLS,) or len(set(ids))!=reserve.CELLS or y.shape!=cdf.shape[1:3]
            or y.dtype.kind not in 'ui' or y.min()<0):
        raise ValueError('Invalid query cells or measured counts')
    return cdf,y


def extend(names,losses,spec):
    """Project onto the 211 ordering to reuse its exact historical mixture calculation."""
    registered = reserve.order(names)
    lookup = {name:i for i,name in enumerate(registered)}
    columns = [lookup[k] for k in reserve.order(names[:120])]
    old,expanded = reserve.extend(names[:120],losses[...,columns],spec)
    weights = slice(len(columns)-1,-1)
    methods = registered[:-1]+old[weights]+[NOMINEE]
    return methods,np.concatenate((losses[...,:-1],expanded[...,weights],losses[...,-1:]),axis=-1)


def analyze(names,methods,expanded,medians,shuffled,draws,marker_draws):
    scores = expanded.mean(1)
    base = reserve.order(names)
    unweighted = np.c_[scores[:,:len(base)-1],scores[:,-1]]
    public,reference = reserve.conventional(base,unweighted,{*names[:38],'cytovi'})
    if len(public)!=781:
        raise ValueError('Public and conventional list changed')
    singles = np.c_[scores[:,:len(names)-1],scores[:,-1]]
    assignment = compare(np.c_[shuffled.mean(1),scores[:,-1]],['random',NOMINEE],draws)
    assignment['permutation_p'] = float((1+(shuffled.mean(0)<=scores[:,-1].mean()).sum())
                                        /(1+shuffled.shape[1]))
    return dict(methods=methods,scores=scores.tolist(),marker_scores=expanded.tolist(),
                median_errors=medians.tolist(),shuffle_scores=shuffled.tolist(),
                primary=compare(scores,methods,draws,True),unweighted=compare(unweighted,base,draws),
                single=compare(singles,names,draws),conventional=compare(reference,public,draws),
                median_singles=compare(medians,names,draws,True),assignment=assignment,
                by_marker={key:compare(expanded[:,j],methods,marker_draws) for j,key in enumerate(TARGETS)})


def measure(files,pools,groups,names,spec,read,*,draws=65536,marker_draws=8192):
    """Read each participant once. Each reference set starts a fresh assignment sequence."""
    rng = {k:np.random.default_rng(20261214212) for k in groups}
    shuffles = {k:[] for k in groups}
    markers,medians,above = [],[],[]
    for i,path in enumerate(files):
        cdf,y = read(path)
        markers.append([reserve.ordered_loss(cdf[:,:,j:j+1],y[:,j:j+1]) for j in range(len(TARGETS))])
        medians.append(reserve.median_error(cdf,y))
        above.append((y>GRID[-1]).sum(0))
        for site,indices in groups.items():
            if i in indices:
                shuffles[site].append(reserve.permuted_scores(cdf[-1],y,rng[site]))
        del cdf
        print(path.stem,flush=True)
    methods,expanded = extend(names,np.asarray(markers),spec)
    studies = {}
    for site,indices in groups.items():
        stats = analyze(names,methods,expanded[indices],np.asarray(medians)[indices],
                        np.asarray(shuffles[site]),draws,marker_draws)
        studies[site] = dict(donors=[files[i].stem for i in indices],pools=[pools[i] for i in indices],
                             grid_overflow=np.asarray(above)[indices].tolist(),**stats)
    return studies


def report(sites,issued,auth):
    return dict(protocol=212,nominee=NOMINEE,grid=GRID.tolist(),markers=list(TARGETS),issued=issued,
                authorization=auth,coefficients_sha256=reserve.FROZEN_HASH,sites=sites,
                primary_sites=list(PRIMARY),secondary_sites=list(SECONDARY),
                claim_eligible_by_size=all(len(sites[k]['donors'])>=15 for k in PRIMARY))


def score(root):
    raw = reserve.FROZEN.read_bytes()
    if sha256(raw).hexdigest()!=reserve.FROZEN_HASH:
        raise ValueError('Historical UK coefficients changed')
    spec = json.loads(raw)
    if not __debug__ or not (root/'issued.sha256').read_bytes().strip():
        raise ValueError('Require a nonempty issuance manifest and active verification assertions')
    issued = reserve.verify_stage(root,'issued')
    auth = json.loads((root/'authorized.json').read_bytes())
    if set(auth['banks'])!=set(PRIMARY):
        raise ValueError('Incorrect acquisitions')
    banks,rosters = {},{}
    for site in PRIMARY:
        contents = (root/(site+'_bank.json')).read_bytes()
        if sha256(contents).hexdigest()!=auth['banks'][site]:
            raise ValueError('Unauthorized numerical bank')
        bank = banks[site] = json.loads(contents)
        if bank['nominee']!=NOMINEE:
            raise ValueError('Wrong registered model')
        check_names(bank['methods'],spec)
        rosters[site] = participants(root,site,bank['entries'])
    if banks['Chongqing']['methods']!=banks['HCC']['methods']:
        raise ValueError('Unequal fields')
    sites = {}
    for site,bank in banks.items():
        sites.update(measure(*rosters[site],bank['methods'],spec,
                             lambda path:read_panel(root,path,bank)))
    return report(sites,issued,auth)


def summary(report):
    for site in PRIMARY+SECONDARY:
        study = report['sites'][site]
        for key in ('primary','unweighted','single','conventional','median_singles','assignment'):
            yield reserve.lines(site,NOMINEE,key,study[key])
        for marker in TARGETS:
            yield reserve.lines(site,NOMINEE,marker,study['by_marker'][marker])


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
        raise ValueError('Existing family 212 results differ')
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
