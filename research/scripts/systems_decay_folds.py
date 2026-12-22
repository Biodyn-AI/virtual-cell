"""Study 739. Separate whole chromosomes before estimating RNA half-times."""
import json
from pathlib import Path
import sys

import numpy as np
from scripts.systems_promoters_issue import ATLAS, REPO, digest, guard, inventory, resources
from scripts.systems_polymerase_controls import folds

PLAN = '8df5ce6dccc37c49fdcc2c9f747f9e8b2abe29806aff829150655f687395a5fb'
REFERENCE = '6697dfcbed94151f7d601daaebbb566129aabdbda92ab8c16393999033c42574'
PROGRAMS = ('Schueler_MCF7','Schueler_HEK293','Lugowski_HEK293','MCF10A')
CODE = ('scripts/systems_decay_folds.py','tests/test_systems_decay_folds.py',
        'scripts/systems_polymerase_controls.py','scripts/systems_promoters_issue.py')


def partition(chrom,half):
    groups = folds(chrom)
    if (half.shape!=(len(chrom),4) or np.any(half<=0.) or np.isinf(half).any()
            or not np.array_equal(np.unique(groups),np.arange(4))):
        raise ValueError('Invalid turnover or chromosome data')
    y = np.log2(half)
    train = np.repeat(y[None],4,axis=0)
    train[groups,np.arange(len(y))] = np.nan
    np.testing.assert_array_equal(np.isfinite(train).sum(0),3*np.isfinite(half))
    return groups,train


def issue(dest):
    root,folder = dest.parent,dest/'issued'
    atlas = root/'2026-12-18-systems-atlas/issued'
    prior = root/'2026-12-18-systems-stability/issued'
    names = [f'train{i}.npz' for i in range(4)]+['assessment.npz']
    allowed = [dest/'plan.md',atlas/'issued.json',atlas/'metadata.npz',
               prior/'issued.json',prior/'stability.npz',folder/'issued.json',
               *(folder/k for k in names)]
    sys.addaudithook(guard(allowed))
    resources()
    if digest(dest/'plan.md')!=PLAN:
        raise ValueError('Unexpected plan')
    paths = inventory(atlas,ATLAS,['metadata.npz'])
    inputs = inventory(prior,REFERENCE,['stability.npz'])
    with np.load(paths['metadata.npz']) as f:
        genes,chrom = f['genes'],f['chromosome']
    with np.load(inputs['stability.npz']) as f:
        np.testing.assert_equal(f['genes'],genes)
        np.testing.assert_equal(f['sources'],['MCF7','HEK293','HEK293_DRUID'])
        half = np.column_stack((f['paired_min'],f['native_min']))
    groups,train = partition(chrom,half)
    observed = np.isfinite(half).sum(0)
    np.testing.assert_equal(observed,[6342,7158,10358,657])
    if len(genes)!=19301 or len(set(genes))!=len(genes):
        raise ValueError('Wrong coding roster')
    report = dict(study=739,plan=PLAN,reference=REFERENCE,atlas=ATLAS,
        code={k:digest(REPO/k) for k in CODE},programs=PROGRAMS,counts=observed.tolist(),files={})
    folder.mkdir()
    for i,name in enumerate(names):
        z = train[i] if i<4 else np.log2(half)
        with (folder/name).open('xb') as f:
            np.savez_compressed(f,genes=genes,chromosome=chrom,fold=groups,programs=PROGRAMS,log2_min=z)
        with np.load(folder/name) as f:
            saved = f['log2_min']
            use = groups!=i
            if np.isfinite(saved[~use]).any():
                raise ValueError('Held observation present')
            np.testing.assert_equal(saved[use],np.log2(half[use]))
        report['files'][name] = digest(folder/name)
    with (folder/'issued.json').open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)
        out.write('\n')
    print('Issued',digest(folder/'issued.json'))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
