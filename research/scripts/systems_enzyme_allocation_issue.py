"""Study 728. Link the integrated simulation to competing enzyme assemblies."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from scripts import systems_capacity as earlier
from scripts.systems_promoters_issue import digest, guard, inventory, REPO, resources
from vhcell.systems_cell import CLOCKS
from vhcell.systems_enzyme_allocation import topology, stocks, capacities, copy_support
from vhcell.systems_metabolic import load_model, PINS

PLAN = '418e87e128a502e738a1e716f8802be96990ea1a8d13eac347ed2e6979a44d20'
PRIMARY = '8d7eddcb40222aced65be27fbca5a226fa53a02a80e0cc83aca05d34c0be587b'
CODE = ('src/vhcell/systems_enzyme_allocation.py','src/vhcell/systems_metabolic.py',
        'scripts/systems_capacity.py','scripts/systems_enzyme_allocation_issue.py',
        'tests/test_systems_enzyme_allocation.py','tests/test_systems_enzyme_allocation_issue.py')


def logic(rules,g,mapping):
    """Compare direct Boolean traversal to incidence logic on 128 gene subsets."""
    valid = g.supply.getnnz(1)>0
    random = np.random.default_rng(728)
    state = random.random((g.incidence.shape[0],128))<random.uniform(.05,.95,128)
    def evaluate(rule):
        if isinstance(rule,str):
            return state[mapping[rule]]
        op,children = rule
        merge = np.logical_and if op=='and' else np.logical_or
        return merge.reduce([evaluate(child) for child in children])
    available = g.incidence.T@(~state).astype(float)==0
    restored = g.supply@available.astype(float)>0
    original = np.stack([evaluate(rules[i]) for i in np.flatnonzero(valid)])
    np.testing.assert_array_equal(restored[valid],original)
    return int(original.size)


def checked(g,amounts,*,absolute=False,keep=None):
    joint,independent = stocks(g,amounts,absolute,keep)
    remaining = amounts-(g.incidence@joint.T).T
    valid = np.isfinite(remaining)&np.isfinite(amounts)&(amounts>0.)
    if (remaining[valid]/amounts[valid]).min()<-1.e-9:
        raise ArithmeticError('Overspent enzyme stock')
    if keep is not None:
        covered = np.asarray(g.incidence[:,keep].getnnz(1))>0
        remaining[:,~covered] = np.nan
    return joint,independent,remaining


def changes(z,unique):
    valid = np.isfinite(z).all(0)
    x = abs(z[:,valid]).max(0)
    if not valid.any() or np.isfinite(z[:,~valid]).any():
        raise ValueError('Partial or absent support')
    limits = (.001,.01)
    return dict(support=int(valid.sum()),peak=float(x.max()),
                all=[int((x>v).sum()) for v in limits],
                unique=[int((x[unique[valid]]>v).sum()) for v in limits])


def inputs(dest):
    root,folder = dest.parent,dest/'issued'
    atlas = root/'2026-12-18-systems-atlas/issued'
    primary = root/'2026-12-18-systems-translation-cell/issued'
    source = root/'2026-12-18-systems-metabolic/sources'
    allowed = [*(atlas/name for name in ('issued.json','metadata.npz','gpr.npz')),
               primary/'primary.json',primary/'coupled.npz',dest/'plan.md',
               source/'mcf10a_regp20.mat',source/'human1_genes.tsv',
               *(folder/k for k in ('issued.json','stock.npz','capacity.npz','assembly.npz','supply.npz'))]
    sys.addaudithook(guard(allowed))
    if digest(dest/'plan.md')!=PLAN or digest(primary/'primary.json')!=PRIMARY:
        raise ValueError('Mismatched simulation or protocol')
    files = inventory(atlas,earlier.ATLAS,['metadata.npz','gpr.npz'])
    with np.load(files['metadata.npz']) as f:
        meta = dict(f)
    model = load_model(source,context='mcf10a')
    mapping,masks = earlier.bind(model,meta,sparse.load_npz(files['gpr.npz']))
    packet = json.loads((primary/'primary.json').read_bytes())
    if (packet['study']!=726 or packet['name']!='coupled'
            or digest(primary/'coupled.npz')!=packet['files']['coupled.npz']):
        raise ValueError('Incorrect protein forecast')
    with np.load(primary/'coupled.npz') as f:
        np.testing.assert_array_equal(f['genes'],meta['genes'])
        np.testing.assert_array_equal(f['minutes'],CLOCKS)
        protein = f['protein']
        mature = np.exp2(protein)
        mature[:,f['partners']] -= f['provisional']
    if (protein.shape!=(16,19301) or not np.isfinite(mature).all() or mature.min()<=0
            or np.max(abs(protein[0]))>1.e-12):
        raise ValueError('Invalid primary abundances')
    np.testing.assert_array_equal(meta['basal_columns'],['rna_rpkm','footprint_rpkm','protein_copies'])
    return model,meta,mapping,masks,protein,mature

def issue(dest):
    resources()
    model,meta,mapping,masks,protein,mature = inputs(dest)
    g = topology(model.rules,mapping,len(meta['genes']))
    np.testing.assert_array_equal(g.supply.getnnz(1)>0,masks['all'])
    if g.incidence.shape!=(19301,1512) or g.supply.shape!=(6662,1512) or masks['all'].sum()!=5518:
        raise ValueError('Different assembly structure')
    count = logic(model.rules,g,mapping)
    resources()
    amount = np.exp2(protein)
    stock,upper,balance = checked(g,amount)
    absolute = checked(g,amount,absolute=True)[0]
    available = checked(g,mature)[0]
    scaled = checked(g,amount*11.)[0]
    np.testing.assert_allclose(scaled,11.*stock,atol=2.e-10,rtol=0.)
    flat = checked(g,np.ones_like(amount[:2]))[0]
    np.testing.assert_array_equal(flat[0],flat[1])
    copies = meta['basal'][:,2]
    selected,copy_mask = copy_support(g,copies)
    copy_stock,copy_upper,copy_balance = checked(g,amount*copies,keep=selected)
    profiles = {k:capacities(g,v) for k,v in dict(shared=stock,absolute=absolute,
        independent=upper,retained=available,copies=copy_stock,copy_independent=copy_upper).items()}
    np.testing.assert_array_equal(np.isfinite(profiles['copies']).all(0),copy_mask)
    for alternative in ('mean','max'):
        profiles[alternative] = np.log2(earlier.folds(model.rules,mapping,protein,
                                                       np.ones(len(copies),bool),alternative))
    unique = masks['unique']
    programs = {k:changes(v,unique) for k,v in profiles.items()}
    difference = {k:changes(v-profiles['shared'],unique) for k,v in profiles.items() if k!='shared'}
    difference['copy_sharing'] = changes(profiles['copies']-profiles['copy_independent'],unique)
    report = dict(study=728,plan=PLAN,primary=PRIMARY,atlas=earlier.ATLAS,
        source={k:PINS[k] for k in ('mcf10a_regp20.mat','human1_genes.tsv')},
        code={k:digest(REPO/k) for k in CODE},logic=count,unique_rules=int(unique.sum()),
        assemblies=g.incidence.shape[1],shared=int((g.incidence.getnnz(1)>1).sum()),
        components=int(g.component.max()+1),largest=int(np.bincount(g.component).max()),
        copy_assemblies=int(selected.sum()),copy_reactions=int(copy_mask.sum()),
        naive_overspend=int(((g.incidence@upper.T).T>amount+1.e-10).any(0).sum()),
        maximum_excess=max(0.,-float(balance.min())),profiles=programs,differences=difference,
        scale_error=float(abs(scaled-11.*stock).max()),files={})
    folder = dest/'issued'
    folder.mkdir()
    for name,matrix in [('assembly',g.incidence),('supply',g.supply)]:
        path = folder/(name+'.npz')
        sparse.save_npz(path,matrix)
        report['files'][path.name] = digest(path)
    path = folder/'stock.npz'
    with path.open('xb') as f:
        np.savez_compressed(f,genes=meta['genes'],minutes=CLOCKS,component=g.component,stock=stock,
            upper=upper,absolute=absolute,retained=available,copy_stock=copy_stock,copy_upper=copy_upper,
            balance=balance,copy_balance=copy_balance,copy_supported=selected)
    report['files'][path.name] = digest(path)
    path = folder/'capacity.npz'
    with path.open('xb') as f:
        np.savez_compressed(f,reactions=model.reaction_ids,minutes=CLOCKS,unique=unique,
                            complete=masks['all'],copy_supported=copy_mask,**profiles)
    report['files'][path.name] = digest(path)
    path = folder/'issued.json'
    with path.open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)
        out.write('\n')
    print('Issued',digest(path),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
