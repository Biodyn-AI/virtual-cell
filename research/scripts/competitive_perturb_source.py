"""Extract authenticated rows from PRnet's deposited LINCS matrix for portable inference."""
import argparse
from hashlib import md5
from pathlib import Path

import numpy as np


def plate_controls(indices, plates, names, limit):
    # Keep the lexicographically first vehicle on each plate, then spread the sample across plates.
    first={}
    for i in indices:
        plate=plates[i]
        if plate not in first or names[i]<names[first[plate]]:
            first[plate]=int(i)
    ordered=[first[k] for k in sorted(first)]
    positions=np.rint(np.linspace(0,len(ordered)-1,min(limit,len(ordered)))).astype(int)
    return [ordered[i] for i in positions]


def labels(obs,key):
    if key in obs['__categories']:
        table=obs['__categories'][key].asstr()[...]
        codes=obs[key][...]
        if codes.min()<0:
            table=np.append(table,'')
        return table[codes]
    return obs[key].asstr()[...]


def extract(path, output):
    import h5py
    observed=md5()
    with path.open('rb') as source:
        for block in iter(lambda:source.read(4<<20),b''):
            observed.update(block)
    if observed.hexdigest()!='feea1ca44028887f96328f331b13928f':
        raise ValueError('LINCS H5AD differs from the Zenodo deposit')
    with h5py.File(path,'r') as store:
        X=store['X']
        if X.shape!=(883269,978):
            raise ValueError(f'Unexpected LINCS dimensions {X.shape}')
        obs=store['obs']
        names=labels(obs,'index')
        if len(set(names))!=len(names):
            raise ValueError('Nonunique LINCS row identities')
        cell=labels(obs,'cell_id')
        kind=labels(obs,'pert_type')
        plates=labels(obs,'rna_plate')
        drug=labels(obs,'pert_iname')
        times=obs['pert_time'][...]
        dose=obs['dose'][...]
        rawdose=obs['pert_dose'][...]
        control=np.flatnonzero((cell=='MCF7')&(kind=='ctl_vehicle')&(times==24)&(dose==0))
        chosen=plate_controls(control,plates,names,64)
        treatment=np.flatnonzero((cell=='MCF7')&(drug=='palbociclib')&(times==24)&(dose>0))
        if not np.allclose(rawdose[treatment],dose[treatment]):
            raise ValueError('Dose encoding differs from measured micromolar concentration')
        gene=store['var/_index'].asstr()[...]
        pair_names=labels(obs,'paired_control_index')[treatment]
        index={name:i for i,name in enumerate(names)}
        pairs=[index[name] for name in pair_names]
        if not all(kind[i]=='ctl_vehicle' and cell[i]=='MCF7' for i in pairs):
            raise ValueError('Unexpected control in published pairing')
        # Scanpy normalize_total without a target uses the positive median total over the input object.
        totals=np.empty(X.shape[0],np.float32)
        for i in range(0,len(totals),4096):
            totals[i:i+4096]=X[i:i+4096].sum(axis=1)
        def rows(indices):
            return np.stack([X[int(i)] for i in indices])
        np.savez_compressed(output,genes=np.asarray(gene,str),vehicles=rows(chosen),
            vehicle_ids=np.asarray(names[chosen],str),vehicle_plates=np.asarray(plates[chosen],str),
            drugs=rows(treatment),pairs=rows(pairs),pair_ids=np.asarray(pair_names,str),
            drug_ids=np.asarray(names[treatment],str),drug_plates=np.asarray(plates[treatment],str),
            doses=dose[treatment],size_target=np.median(totals[totals>0]),n_controls=len(control),
            n_control_plates=len(np.unique(plates[control])),cell_names=np.asarray(np.unique(cell),str),
            condition_smiles=np.asarray(str(labels(obs,'SMILES')[treatment[0]])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('h5ad',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    extract(args.h5ad,args.output)
