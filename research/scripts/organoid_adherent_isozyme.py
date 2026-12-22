"""Fit Human2 alternate-enzyme effects on development donors and predict new organoids."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import nnls
from fitness_transfer_v2_inputs import enzyme_supply
from organoid_adherent_transfer import STUDY
from organoid_trplet import digest
from organoid_trplet_score import axis_map


def fit_effect(features, residual, new_features):
    # Missing fitness is permitted. Center on the same donors that contributed to each target.
    measured=np.isfinite(residual)
    center=np.where(measured,features,np.nan)
    center=np.nanmean(center,axis=1,keepdims=True)
    truth=residual-np.nanmean(residual,axis=0)
    weights,_=nnls(-(features-center)[:,measured].T,truth[measured])
    delta=-np.einsum('f,fig->ig',weights,new_features-center)
    return weights,delta


def freeze(root):
    analyses=root/'analyses'; study=analyses/STUDY;fit=analyses/'2026-12-05-organoid-recipient-current36'
    if (study/'outcome_receipt.json').exists():
        raise ValueError('Adherent outcomes have been opened')
    source=analyses/'2026-11-30-fitness-transfer/human2.xml'
    if digest(source)!='dc0efd8009a8b680bde7040440f2e3592027dd118833445092ebd8d7bc425ddf':
        raise ValueError('Unexpected Human2 reaction model')
    with np.load(study/'query.npz') as query,np.load(fit/'portable_model.npz') as training,np.load(fit/'all/anchor_forecast.npz') as anchor:
        if not np.array_equal(query['genes'],training['rna_genes']) or not np.array_equal(training['genes'],anchor['genes']):
            raise ValueError('Training and new features use different genes')
        ignored=json.loads((study/'query.json').read_text())['unmapped']
        measured=~np.isin(query['genes'],ignored)
        symbols=query['genes'][measured];ids=query['ids']
        historical=training['expression'][:,measured].astype(float)
        observed=training['outcomes'].astype(float)-.5*anchor['training_deviations']
        new_query=query['tpm'][:,measured]
        amounts=np.vstack([np.exp2(historical)-1,new_query])
        shares,eligible=enzyme_supply(ET.parse(source).getroot(),symbols,amounts)
        target_genes=training['genes']
    genes=target_genes[np.isin(target_genes,symbols[eligible])]
    cols=axis_map(symbols,genes);target=axis_map(target_genes,genes)
    nc=len(historical)
    own=np.log2(1+amounts[:,cols]);fraction=shares[:,cols]
    shuffled=fraction[:,np.random.default_rng(515).permutation(len(genes))]
    with np.load(study/'project_forecasts.npz') as base:
        at=base['methods'].tolist().index('conventional_plus_0.5')
        baseline=base['forecasts'][at][:,axis_map(base['genes'],genes)]
    bank={'unmodified_format_forecast':baseline};coef={}
    for name,predictors in [('own_RNA',[own]),('Human2_share',[fraction]),('own_RNA_and_Human2',[own,fraction]),
                            ('own_RNA_and_shuffled_share',[own,shuffled])]:
        x=np.stack(predictors)
        weights,delta=fit_effect(x[:,:nc],observed[:,target],x[:,nc:])
        coef[name]=weights.tolist();bank[name]=baseline+delta
    path=study/'isozyme_forecasts.npz'
    np.savez_compressed(path,genes=genes,ids=ids,methods=np.array(list(bank)),forecasts=np.array(list(bank.values()),dtype='f4'))
    rec=dict(utc=datetime.now(timezone.utc).isoformat(),genes=len(genes),models=len(ids),calibration_donors=nc,
             coefficients=coef,sha256=digest(path),source_sha256=digest(source),project_sha256=digest(study/'project_forecasts.npz'),
             training_anchor_sha256=digest(fit/'all/anchor_forecast.npz'))
    (study/'isozyme_seal.json').write_text(json.dumps(rec,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    freeze(args.root)
