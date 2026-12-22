"""Study 650. Generate cross-cell-line curves before accessing MCF10A assays."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from scripts.systems_promoters_issue import (ATLAS, ISSUE, CHROMATIN, STABILITY,
    REPO, digest, guard as external_guard, inventory, resources)
from vhcell.systems_conservation import AT, OUT, SIGNALS, scheme
from vhcell.systems_promoters import context

PLAN = 'e7f68de87035b6cfa273d90099d1104794ae05c994a7a883fe6cd08c29b4bae4'
REFERENCE = '1300443a81731b17c5cdfae2784baeae59422dfe1870d88367b9de4484f7ba71'
INPUTS = {'594':(ISSUE,'drivers.json'),'622':(ATLAS,'metadata.npz'),
          '632':(CHROMATIN,'priors.npz'),'634':(STABILITY,'stability.npz'),
          '649':(REFERENCE,'reference.npz')}


def source(bank,genes):
    measured = np.ones((4,7),dtype=bool)
    measured[3,5] = False
    if (not np.array_equal(bank['measured'],measured)
            or not np.array_equal(bank['genes'],genes)
            or not np.array_equal(bank['doses'],[.1,.5,1.,10.])
            or not np.array_equal(bank['minutes'],AT)):
        raise ValueError('Donor support or schedule changed')
    return bank['y'][:,:3].copy(),bank['strict'][:,:3].copy()


def guard(paths):
    audit = external_guard(paths)
    allowed = {os.path.realpath(p) for p in paths}

    def check(event,args):
        audit(event,args)
        if event=='open' and isinstance(args[0],(str,bytes)):
            p = os.path.realpath(os.fsdecode(args[0]))
            if p not in allowed and ('/results/' in p or p.endswith(('.npz','/issued.json'))):
                raise PermissionError('Foreign forecast or assessment')
    return check


def issue(dest,*roots):
    dest = dest/'issued'
    sources = dict(zip(INPUTS,roots,strict=True))
    inputs = [root/'issued'/k for i,root in sources.items() for k in ('issued.json',INPUTS[i][1])]
    outputs = [dest/k for k in ('issued.json','curves.npz')]
    sys.addaudithook(guard(inputs+outputs))
    if digest(REPO/'docs/repeat_systems_conservation_plan.md')!=PLAN:
        raise ValueError('Plan changed')
    resources()
    paths = {}
    for i,root in sources.items():
        pin,name = INPUTS[i]
        paths[i] = inventory(root/'issued',pin,[name])[name]
    driver = np.asarray(json.loads(paths['594'].read_bytes())['tight'])
    with np.load(paths['622']) as meta, np.load(paths['632']) as chrom, np.load(paths['634']) as rna:
        genes = meta['genes']
        if len(genes)!=19301 or len(set(genes))!=19301:
            raise ValueError('Gene roster changed')
        for other in (chrom,rna):
            np.testing.assert_array_equal(genes,other['genes'])
        g,tau = context(chrom)
        delay = np.where(np.isnan(meta['delay_min']),10.,meta['delay_min'])
        half = np.where(np.isnan(rna['rna_half_min']),240.,rna['rna_half_min'])
    with np.load(paths['649']) as donor:
        y,strict = source(donor,genes)
    forecasts,details = scheme(y,strict,driver,np.column_stack([tau,delay,half,g]))
    if (details['measured'],details['strict'])!=(11158,6676):
        raise ValueError('Donor coverage changed')
    dest.mkdir()
    with (dest/'curves.npz').open('xb') as f:
        np.savez_compressed(f,genes=genes,minutes=OUT,support=np.isfinite(y[:,0,0]),
                            stringent=np.isfinite(strict[:,0,0]),**forecasts)
    code = ['scripts/systems_conservation_issue.py','src/vhcell/systems_conservation.py',
            'scripts/systems_promoters_issue.py','scripts/systems_proteostasis_issue.py',
            'src/vhcell/systems_promoters.py','scripts/systems_cell_issue.py']
    receipt = dict(plan=PLAN,study=650,nominee=SIGNALS[0],models=list(SIGNALS),
                   inputs=INPUTS,details=details,code={p:digest(REPO/p) for p in code},
                   files={'curves.npz':digest(dest/'curves.npz')})
    with (dest/'issued.json').open('x') as out:
        print(json.dumps(receipt,indent=2),file=out)
    print(details['posterior_above_half'],details['moved_001'],len(SIGNALS))
    print(digest(dest/'issued.json'))


if __name__=='__main__':
    issue(*map(Path,sys.argv[1:]))
