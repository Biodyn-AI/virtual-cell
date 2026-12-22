"""Issue predictions on a single assay. Keep target values outside every released forecast."""
import json
from pathlib import Path
import sys

import numpy as np

from scripts import systems_polysomes_context as study
from scripts.systems_cell_issue import digest
from scripts.systems_polysomes_staging import identifiers
from vhcell.systems_polysomes_context import MODES, split_axis


def synthetic(priors):
    """Four reference rotations with synthetic signals on a real technical roster."""
    rng = np.random.default_rng(706)
    n = len(priors['genes'])
    features = rng.normal(size=(n,4,6))
    features[:,:,2] = features[:,:,0]-features[:,:,1]
    features[:,:,3:5] = rng.uniform(size=(n,4,2))
    features[:,:,5] = rng.integers(1,6,(n,1))
    levels = rng.normal(size=(n,4,2,2))
    levels[:,:,0,:] = features[:,:,:2]
    levels[:,:,1,1] += .2*features[:,:,1]**2
    return dict(site=np.array('Synthetic'),features=features,levels=levels,
                **{k:priors[k] for k in ('genes','chromosome','common')})


def validate(packet,priors,site):
    if (str(packet['site'])!=site or site not in ('Trento','Brown')
            or any(not np.array_equal(packet[k],priors[k]) for k in
                ('genes','chromosome','common','trento','brown'))
            or not np.array_equal(packet['ids'],identifiers(site))):
        raise ValueError('Wrong assay')
    n,r = len(priors['genes']),len(identifiers(site))
    if packet['features'].shape!=(n,r,6) or packet['levels'].shape!=(n,r,2,2):
        raise ValueError('Missing rotations')


def save(path,priors,panel,forecasts,rotations):
    idx = np.flatnonzero(priors[panel])
    values = {k:np.broadcast_to(v[idx,None],(len(idx),rotations)) for k,v in priors['external'].items()}
    if set(values)&set(forecasts):
        raise ValueError('Repeated predictions')
    values.update(forecasts)
    bank = np.stack(list(values.values()))
    if bank.shape!=(len(values),len(idx),rotations) or not np.isfinite(bank).all():
        raise ValueError('Missing or invalid predictions')
    with path.open('xb') as f:
        np.savez_compressed(f,indices=idx,genes=priors['genes'][idx],chromosome=priors['chromosome'][idx],
                            names=np.array(list(values)),predictions=bank)
    return list(values)


def issue(packet,priors,panel,center,dest):
    """Run separately per site, panel and normalization with no access to the other site."""
    dest.mkdir()
    forecasts = {}
    for mode in MODES:
        values = study.run_mode(packet,panel,center,priors,mode,dest/mode)
        if set(forecasts)&set(values):
            raise ValueError('Duplicated candidate')
        forecasts.update(values)
    names = save(dest/'forecasts.npz',priors,panel,forecasts,packet['features'].shape[1])
    chrom = priors['chromosome'][priors[panel]]
    folds = split_axis(chrom)
    groups = study.groups_for(names)
    if len(names)!=146 or len(groups['original'])!=103 or len(groups['exogenous'])!=115:
        raise ValueError('Unregistered roster')
    report = dict(study=706,plan=study.PLAN,panel=panel,center=center,site=str(packet['site']),
                  methods=names,groups=groups,genes=len(chrom),rotations=packet['features'].shape[1],
                  folds=[sorted(set(chrom[folds==i])) for i in range(4)],
                  files={str(p.relative_to(dest)):digest(p) for p in sorted(dest.rglob('*')) if p.is_file()})
    path = dest/'issued.json'
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Issued',digest(path),flush=True)
    return report


if __name__=='__main__':
    # Real data enter only through the separate locked evaluation.
    root = Path(sys.argv[1])
    if digest(root/'plan.md')!=study.PLAN:
        raise ValueError('Wrong plan')
    priors = study.load_priors(root.parent)
    issue(synthetic(priors),priors,'common','training',root/'rehearsal')
