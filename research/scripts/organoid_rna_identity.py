"""Screen for high-similarity organoid RNA profiles across two institutions."""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd


def standardized_profiles(matrix):
    scaled = (matrix-np.median(matrix, axis=0))/np.maximum(np.std(matrix, axis=0), .5)
    centered = scaled-scaled.mean(axis=1, keepdims=True)
    lengths = np.linalg.norm(centered, axis=1, keepdims=True)
    return np.divide(centered, lengths, out=np.zeros_like(centered), where=lengths>0)


def compare_profiles(a, tissue_a, b, tissue_b):
    correlations = np.full((len(a), len(b)), np.nan)
    for tissue in set(tissue_a) & set(tissue_b):
        left = np.flatnonzero(tissue_a==tissue)
        right = np.flatnonzero(tissue_b==tissue)
        if min(len(left), len(right)) >= 3:
            correlations[np.ix_(left, right)] = standardized_profiles(a[left]) @ standardized_profiles(b[right]).T
    return correlations


def audit(root):
    archive = root/'source-archives/organoid-fitness-published/validation.zip'
    analysis = root/'analyses'
    with np.load(analysis/'2026-11-30-organoid-fitness/org_inputs.npz') as sg, np.load(analysis/'2026-11-30-organoid-assay/queries.npz') as br:
        if not np.array_equal(sg['genes'], br['genes']):
            raise ValueError('The two historical expression matrices must have the same genes')
        a, b = sg['expr'].astype(float), br['expr'].astype(float)
        # Exclude unmeasured Broad genes filled with a shared Sanger median in the archive.
        use = np.isfinite(a).all(0) & np.isfinite(b).all(0) & (np.ptp(a,axis=0)>0) & (np.ptp(b,axis=0)>0)
        sids, bids = sg['ids'], br['ids']
        patients = sg['patient']
        tissues, btissues = sg['tissue'], br['tissue']
        scores = compare_profiles(a[:,use], tissues, b[:,use], btissues)
    passport = pd.read_csv(analysis/'2026-11-30-fitness-transfer/models.csv').set_index('model_id').loc[sids]
    with zipfile.ZipFile(archive) as source:
        name = next(n for n in source.namelist() if n.endswith('sanger_independent_cohort_excluded_14.csv'))
        registered = pd.read_csv(source.open(name))
    model_index = dict(zip(passport.model_name,range(len(sids))))
    b_index = {v:i for i,v in enumerate(bids)}
    controls = {(model_index[r.sanger_ID], b_index[r.broad_model_id]) for r in registered.itertuples()
                if r.sanger_ID in model_index and r.broad_model_id in b_index}
    finite = np.isfinite(scores)
    safe = np.where(finite,scores,-np.inf)
    nearest_b, nearest_s = safe.argmax(1), safe.argmax(0)
    def pair(i,j):
        return dict(sanger=str(sids[i]), sanger_patient=str(patients[i]), broad=str(bids[j]), tissue=str(tissues[i]),
                    correlation=float(scores[i,j]), mutual=bool(nearest_b[i]==j and nearest_s[j]==i),
                    same_model_in_registry=(i,j) in controls)
    with np.load(analysis/'2026-12-05-organoid-recipient-current36/sanger_return_forecast.npz') as returned:
        test = np.isin(sids, returned['ids'])
    with np.load(analysis/'2026-12-05-organoid-recipient-current36/training.npz') as broads:
        prior = np.isin(bids, broads['cal_models'])
        target = np.isin(bids, broads['held_models'])
    with np.load(analysis/'2026-11-30-organoid-assay/priors.npz') as training:
        source = np.isin(patients, training['org_patients'])
    def subset(left, right):
        pairs = sorted((pair(i,j) for i,j in zip(*np.where(left[:,None] & right & finite))),
                       key=lambda row:-row['correlation'])
        return dict(comparable_pairs=len(pairs), sanger_models=len({p['sanger'] for p in pairs}),
                    broad_models=len({p['broad'] for p in pairs}), strongest=pairs[:5],
                    high_similarity=[p for p in pairs if p['correlation']>=.7 and p['mutual']])
    present_controls = [pair(i,j) for i,j in sorted(controls) if finite[i,j]]
    broad_control = np.ones(len(bids),bool)
    return dict(genes=int(use.sum()), controls_present=len(controls), controls_assessable=present_controls,
                held_sanger_to_broad_calibration=subset(test,prior),
                historical_sanger_to_broad_targets=subset(source,target),
                all_sanger_to_all_broad=subset(np.ones(len(sids),bool),broad_control))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.root),indent=2,allow_nan=False)+'\n')
