"""Fit and freeze a donor-level screen nomination model using historical RNA and fitness."""
import argparse
import itertools
import json
from datetime import datetime, timezone
from math import factorial, prod
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

from predict_organoid_nomination_v2 import source_transfer, predict
from organoid_fitness_score import patient_means
from organoid_recipient_calibration_return import eligible
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from organoid_weke_score import ADHERENT, CURRENT, SANGER


STUDY = '2026-12-05-organoid-nomination-v2'
FEATURES = ['local_mean', 'local_median', 'local_sd', 'local_log_odds', 'threshold_distance',
            'ridge_mean_shift', 'ridge_event_shift', 'cis_mean_shift', 'cis_event_shift',
            'line_mean', 'line_log_odds']


def local_features(observed, exclude=None):
    if exclude is not None:
        observed = np.delete(observed, exclude, axis=0)
    count = np.isfinite(observed).sum(0)
    if (count == 0).any():
        raise ValueError('Insufficient historical measurements of a target')
    hits = np.sum(observed < -.5, axis=0)
    mean = np.nanmean(observed, axis=0)
    sd = np.nanstd(observed, axis=0)
    # Half a positive/negative observation makes event rates finite at both limits.
    return np.column_stack((mean, np.nanmedian(observed, axis=0), sd,
                            logit((hits + .5) / (count + 1)), (-.5 - mean)/(sd + .05)))


def fit(observed, external):
    # The local event summaries used by each training example exclude its donor.
    size = observed.size
    matrix = np.empty((size, len(FEATURES)), dtype='f4')
    for i, block in enumerate(matrix.reshape((*observed.shape, -1))):
        block[:,:5] = local_features(observed, exclude=i)
        block[:,5:] = external[i]
    valid = np.isfinite(observed).ravel()
    x = matrix[valid]
    center = x.mean(axis=0,dtype=float)
    scale = np.maximum(x.std(axis=0,dtype=float),1e-6)
    classifier = LogisticRegression(C=1.,max_iter=160,tol=1e-7)
    classifier.fit((x-center)/scale, (observed<-.5).ravel()[valid])
    if classifier.n_iter_[0] >= classifier.max_iter:
        raise ValueError('Historical event model did not converge')
    coeff = classifier.coef_[0]/scale
    intercept = classifier.intercept_[0] - center@coeff
    return dict(local=local_features(observed), external_mean=external.mean(0),
                weights=coeff, intercept=intercept)


def conventional_reference(studies):
    prior=studies/'2026-11-30-organoid-assay/priors.npz'
    expected=json.loads((prior.parent/'assay_seal.json').read_text())['input_sha']
    if digest(prior)!=expected:raise ValueError('Historical conventional reference changed')
    blocked=json.loads((studies/'2026-12-05-weke/query-overlap.json').read_text())
    with np.load(prior) as b:
        src=b['genes']; retained=~np.isin(b['line_ids'],blocked['blocked_reference_models'])
        groups=b['line_patients'][retained]; unique=np.unique(groups)
        source_x=patient_means(b['lx'][retained],groups,unique).astype('f4')
        source_y=patient_means(b['ly'][retained],groups,unique).astype('f4')
    return src,source_x,source_y,int(retained.sum()),unique


def prepare(root):
    studies = root/'analyses'; local = studies/CURRENT; native = studies/SANGER
    prior = studies/'2026-11-30-organoid-assay/priors.npz'
    with np.load(local/'training.npz') as b, np.load(studies/'2026-11-30-organoid-assay/queries.npz') as axes:
        genes=b['genes']; rna=axes['genes']; by=b['train_y']; bu=b['units'][:len(by)]
        broad_tpm=b['expression'][:len(by)]
        held=b['held_models']; held=held[held!='ACH-003330']; br=axis_map(axes['ids'],held)
        dome_tpm=axes['expr'][br]; dome_ids=held
    with np.load(studies/ADHERENT/'query.npz') as b:
        ordered=axis_map(b['genes'],rna); ader_tpm=np.log2(1+b['tpm'][:,ordered]); ader_ids=b['ids']
    with np.load(native/'org_inputs.npz') as b:
        ids=b['ids']; donors=b['patient']; held=b['held']; sx=b['expr'][:,axis_map(b['genes'],rna)]
        keep,spec=eligible(root,ids,donors,held,local); train=keep & ~held; test=keep & held
        su=np.unique(donors[train]); sy=patient_means(b['y'][keep[~held]][:,axis_map(b['genes'],genes)],donors[train],su)
        sx_train=patient_means(sx[train],donors[train],su); sx_test=sx[test]; s_ids=ids[test]
    if set(su)&set(donors[test]) or spec['eligible_held_donors']!=46:
        raise ValueError('Sanger donor identity or split has changed')
    src,source_x,source_y,source_models,unique=conventional_reference(studies)
    col=axis_map(rna,src); out=axis_map(src,genes)
    incoming=[broad_tpm,sx_train,ader_tpm,dome_tpm,sx_test]
    stacked=np.vstack([q[:,col] for q in incoming]).astype('f4')
    ext=np.split(source_transfer(source_x,source_y,stacked)[:,out],np.cumsum([len(x) for x in incoming[:-1]]))
    info=dict(conventional_models=source_models,conventional_donors=len(unique),broad_donors=bu.tolist(),
              sanger_training_donors=su.tolist(),source_sha256=digest(prior),source_expression_axis=len(src))
    return genes, by, sy, ext, [ader_ids,dome_ids,s_ids], info


def freeze(root):
    folder=root/'analyses'/STUDY;folder.mkdir(exist_ok=True)
    if (folder/'seal.json').exists():
        raise ValueError('A nomination forecast is already frozen')
    genes, broad, sanger, ext, ids, info=prepare(root)
    fitted={name:fit(obs,x) for name,obs,x in zip(('broad','sanger'),(broad,sanger),ext[:2])}
    for lab,parameters in fitted.items():
        np.savez_compressed(folder/(lab+'_parameters.npz'),genes=genes,features=FEATURES,**parameters)
    for cohort,x,labels in zip(('adherent','dome','sanger'),ext[2:],ids):
        forecasts={}
        for lab,parameters in fitted.items():
            for static in (False,True):
                key=lab+('_static' if static else '_individual')
                forecasts[key]=predict(parameters,x,static)
        np.savez_compressed(folder/(cohort+'.npz'),genes=genes,ids=labels,**forecasts)
    np.savez_compressed(folder/'eligibility.npz',genes=genes,events=np.sum(broad<-.5,axis=0),
                        observed=np.isfinite(broad).sum(0))
    info.update(files={p.name:digest(p) for p in sorted(folder.glob('*.npz'))},
                frozen_utc=datetime.now(timezone.utc).isoformat())
    (folder/'seal.json').write_text(json.dumps(info,indent=2)+'\n')


def paired_hits(truth, nominations, tissue):
    # Rows are the measured donor and columns the donor used to nominate genes.
    match=truth[:,nominations].sum(axis=2); diag=np.diag(match)
    groups=[np.flatnonzero(tissue==t) for t in np.unique(tissue)]
    groups=[g for g in groups if len(g)>1]
    n=sum(map(len,groups));budget=nominations.shape[1]
    if not n:
        return dict(hits=diag.tolist(),paired_donors=0,within_tissue_matched=None,within_tissue_swapped=None,permutation_p=None)
    observed=sum(diag[g].sum() for g in groups)
    swapped=sum((match[np.ix_(g,g)].sum()-diag[g].sum())/(len(g)-1) for g in groups)
    combinations=prod(factorial(len(g)) for g in groups)
    if combinations<=4000:
        sums=[np.array([match[g,perm].sum() for perm in itertools.permutations(g)]) for g in groups]
        null=np.array([sum(v) for v in itertools.product(*sums)])
        p=float(np.mean(null>=observed))
    else:
        rng=np.random.default_rng(413173);null=np.zeros(4000,dtype=int)
        for g in groups:
            permutations=np.argsort(rng.random((4000,len(g))),axis=1)
            null+=match[g,g[permutations]].sum(1)
        p=float((1+np.sum(null>=observed))/(1+len(null)))
    return dict(hits=diag.tolist(),paired_donors=n,within_tissue_matched=float(observed/(n*budget)),
                within_tissue_swapped=float(swapped/(n*budget)),permutation_p=p)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    freeze(parser.parse_args().root)
