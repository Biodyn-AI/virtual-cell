"""Learn an RNA-based forecast of between-patient differences using source-patient folds."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from organoid_fitness_assay import cell_folds, experts


COMPONENTS = ('ridge_4.0','own_rna','tissue','ridge_1.0','neighbors')


def patient_means(matrix, patients):
    return np.stack([matrix[patients==patient].mean(0,dtype=np.float64) for patient in np.unique(patients)])


def patient_center(matrix, patients):
    by_patient=patient_means(matrix,patients)
    return by_patient-by_patient.mean(0)


def simplex_weights(gram, cross):
    """Minimize residual squared error with nonnegative weights summing to one."""
    scale=max(float(np.max(np.diag(gram))),1.)
    gram=gram/scale
    cross=cross/scale
    k=len(cross)
    solution=minimize(lambda w: .5*w@gram@w-w@cross, np.full(k,1/k),
                      jac=lambda w:gram@w-cross,method='SLSQP',bounds=[(0.,1.)]*k,
                      constraints={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones_like(w)},
                      options={'maxiter':500,'ftol':1e-12})
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.x


def predict(folder, output):
    with np.load(folder/'priors.npz',allow_pickle=False) as d:
        lx,ly,lt=(d[n] for n in ('lx','ly','lt'))
        x,y,t,patients=(d[n] for n in ('ox','oy','ot','org_patients'))
        q,qt,eligible,ids,genes=(d[n] for n in ('qx','qt','eligible','ids','genes'))
    n=len(x)
    query=np.vstack((x,q))
    tissues=np.r_[t,qt]
    broad=experts(lx,ly,lt,query,tissues)
    anchor=patient_means(broad['ridge_4.0'][:n],patients).mean(0)
    names=['zero']+['broad_'+key for key in COMPONENTS]+['sanger_'+key for key in COMPONENTS]
    # Store only sufficient statistics across patient-held folds, not prediction triplets for every gene.
    variability=np.median(abs(y-np.median(y,axis=0)),axis=0)
    bins=np.searchsorted(np.quantile(variability[eligible],[.25,.5,.75]),variability)
    k=len(names)
    gram=np.zeros((4,k,k))
    cross=np.zeros((4,k))
    fold=cell_folds(patients)
    for f in np.unique(fold):
        held=fold==f
        organ=experts(x[~held],y[~held],t[~held],x[held],t[held])
        obs=patient_center(y[held],patients[held])
        pieces=[np.zeros_like(obs)]
        pieces.extend(patient_center(broad[key][:n][held],patients[held]) for key in COMPONENTS)
        pieces.extend(patient_center(organ[key],patients[held]) for key in COMPONENTS)
        for group in range(4):
            keep=(bins==group)&eligible
            design=np.stack([m[:,keep].ravel() for m in pieces],axis=1)
            gram[group]+=design.T@design
            cross[group]+=design.T@obs[:,keep].ravel()
    shared=simplex_weights(gram.sum(0),cross.sum(0))
    weights=np.stack([.5*simplex_weights(g,c)+.5*shared for g,c in zip(gram,cross)])
    organ=experts(x,y,t,query,tissues)
    delta=[np.zeros((len(q),len(genes)))]
    for bank in [broad,organ]:
        for key in COMPONENTS:
            delta.append(bank[key][n:]-patient_means(bank[key][:n],patients).mean(0))
    target_ix=np.flatnonzero(np.isin(ids,['ACH-002958','ACH-003040','ACH-003052']))
    def views(values):
        return values.mean(0),values[target_ix]
    methods={name:views(anchor+v) for name,v in zip(names,delta)}
    methods['uniform_deviations']=views(anchor+sum(delta)/len(delta))
    methods['shared_deviations']=views(anchor+sum(w*v for w,v in zip(shared,delta)))
    methods['centered_patient_mix']=views(anchor+sum(weights[bins,i]*v for i,v in enumerate(delta)))
    output.mkdir(exist_ok=True,parents=True)
    file=output/'forecast.npz'
    np.savez_compressed(file,methods=np.array(list(methods)),genes=genes,eligible=eligible,mean_ids=ids,
                        mean=np.stack([v[0] for v in methods.values()]),native=ids[target_ix],
                        single=np.stack([v[1] for v in methods.values()]))
    record={'forecast_sha':hashlib.sha256(file.read_bytes()).hexdigest(),
            'input_sha':hashlib.sha256((folder/'priors.npz').read_bytes()).hexdigest(),
            'components':names,'shared_weights':shared.tolist(),'bin_weights':weights.tolist(),
            'lines':len(lx),'development_patients':len(np.unique(patients)),'queries':len(q)}
    (output/'seal.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    predict(args.folder,args.output)
