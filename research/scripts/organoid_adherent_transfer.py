"""Evaluate frozen organoid fitness predictors in separately released adherent screens."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
import pandas as pd
from acquire_broad_organoid_screens import read_chunk, MATRIX_URL
from organoid_fitness_assay import tissues
from organoid_fitness_published import match_symbols
from organoid_trplet import digest

EXPRESSION_URL = 'https://depmap.org/portal/breadbox/datasets/matrix/c92ffdd1-3a76-4d9b-8888-48d3b613fa06?strict=true'
STUDY = '2026-12-05-organoid-adherent-transfer'
META = '2026-12-05-broad-organoid-cohort-metadata'
SCREEN = '2026-12-05-broad-nextgen-index'


def expression_map(symbols, features, info):
    labels = pd.Index([f['label'] for f in features])
    unique = ~labels.duplicated(keep=False)
    direct = {label:i for i,(label,keep) in enumerate(zip(labels,unique)) if keep}
    fallback = match_symbols(symbols, ['ENTREZ:'+f['id'] for f in features], info)
    return np.array([direct.get(symbol, pos) for symbol,pos in zip(symbols,fallback)])


def download(folder, samples, features, url):
    folder.mkdir(exist_ok=True,parents=True)
    keys = [f['id'] for f in features]
    def fetch(start):
        return read_chunk(folder,samples,keys[start:start+768],start,False,url)
    with ThreadPoolExecutor(max_workers=4) as pool:
        blocks = list(pool.map(fetch, range(0,len(keys),768)))
    (folder/'requests.json').write_text(json.dumps(dict(url=url,samples=samples,blocks=[r for _,r in blocks]),indent=2)+'\n')
    return np.column_stack([matrix for matrix,_ in blocks])


def registry(root):
    sources = root/'source-archives'
    annotations = pd.read_csv(sources/META/'other_organoid_screens.csv').set_index('ModelID',verify_integrity=True)
    overlaps = pd.read_csv(sources/META/'adherent14_source_overlap.csv').set_index('ModelID',verify_integrity=True).loc[annotations.index]
    controls = json.loads((sources/SCREEN/'manuscript_433_control_screens.json').read_text())
    if not annotations.PatientID.equals(overlaps.PatientID) or not annotations.ScreenID.equals(overlaps.ScreenID):
        raise ValueError('Adherent donor registry and screen identities differ')
    if set(annotations.ScreenID) & {r['ScreenID'] for r in controls}:
        raise ValueError('A held culture contributed to the conventional reference')
    if overlaps[['Cal36','Project1046','Training1121','Sanger106Identified']].any().any():
        raise ValueError('Identified training-donor overlap')
    if annotations.PatientID.duplicated().any() or not (annotations.ScreenType=='2DO').all():
        raise ValueError('Invalid donor or culture format')
    old = pd.read_csv(sources/'organoid-fitness-published/screen_metadata.csv').set_index('ScreenID')
    annotations['OncotreeCode'] = old['OncotreeCode'].reindex(annotations.ScreenID).to_numpy()
    annotations['tissue'] = tissues(annotations)
    annotations['primary'] = ~overlaps.AnyDome94
    return annotations


def query(root):
    study = root/'analyses'/STUDY
    metadata = registry(root)
    features = json.loads((root/'source-archives/2026-12-05-broad-organoid-rna-identity/feature-ids.json').read_text())
    src = root/'source-archives/organoid-fitness-published'
    info = pd.read_csv(src/'Homo_sapiens.gene_info.gz',sep='\t',usecols=['GeneID','Symbol','Synonyms'])
    with np.load(root/'analyses/2026-11-30-organoid-fitness/org_inputs.npz') as sanger:
        genes = sanger['genes']
        median = np.median(sanger['expr'][~sanger['held']],axis=0)
    cols = expression_map(genes,features,info)
    observed = download(root/'source-archives'/STUDY/'expression',metadata.index.tolist(),features,EXPRESSION_URL)
    filled = np.broadcast_to(median,(len(metadata),len(genes))).copy().astype(float)
    filled[:,cols>=0] = observed[:,cols[cols>=0]]
    missing = ~np.isfinite(filled)
    filled = np.where(missing,median,filled)
    study.mkdir(exist_ok=True,parents=True)
    metadata.to_csv(study/'roster.csv')
    np.savez_compressed(study/'query.npz',genes=genes,ids=metadata.index.to_numpy(str),tissues=metadata.tissue.to_numpy(str),
                        tpm=np.exp2(filled)-1)
    details = dict(models=len(metadata),primary=int(metadata.primary.sum()),genes=len(genes),unmapped=genes[cols<0].tolist(),
                   imputed_nonfinite=int(missing.sum()),query_sha256=digest(study/'query.npz'),utc=datetime.now(timezone.utc).isoformat())
    (study/'query.json').write_text(json.dumps(details,indent=2)+'\n')


def build_forecasts(root):
    from organoid_trplet_score import axis_map
    from predict_organoid_recipient_calibration import components
    study = root/'analyses'/STUDY
    studies = root/'analyses'
    fit = studies/'2026-12-05-organoid-recipient-current36'
    if digest(study/'query.npz')!=json.loads((study/'query.json').read_text())['query_sha256']:
        raise ValueError('Adherent expression changed after alignment')
    with np.load(study/'query.npz') as query_input:
        ids = query_input['ids']
        genes,bank,names,coefficients,bins,_ = components(studies,fit,query_input)
    registered = np.einsum('gm,mig->ig',coefficients[bins],np.stack([bank[n] for n in names])).astype('f4')
    bank['registered_ensemble'] = registered
    with np.load(fit/'portable_anchor.npz') as anchor, np.load(root/'source-archives'/SCREEN/'control_433_gene_mean.npz') as controls:
        if not np.array_equal(anchor['genes'],genes):
            raise ValueError('Gene identities in the anchor differ')
        delta = registered-anchor['center']
        mean433 = controls['mean'][axis_map(controls['symbol'],genes)]
        for kind in ('433','local'):
            level = anchor['anchor_'+kind]
            bank['static_'+kind] = np.broadcast_to(level,registered.shape)
            bank['anchored_'+kind] = level+anchor['weight_'+kind]*delta
            bank['anchored_'+kind+'_075'] = level+.75*delta
        for weight in [0,.25,.5,.75,1]:
            bank['conventional_plus_'+str(weight)] = mean433+weight*delta
    with np.load(fit/'portable_model.npz') as b:
        for name,training in zip(b['prior_names'],b['prior_train']):
            difference = bank['raw_'+name]-training.mean(axis=0)
            for w in (.5,1.):
                bank['conventional_'+name+'_'+str(w)] = mean433+w*difference
    # The historical organoid median has no individual deviations. This makes its
    # equal-weight forecast one half the historic RNA ridge plus a fixed gene level.
    genome = studies/'2026-12-05-organoid-genome-by-patient'
    with np.load(genome/'axes.npz') as ax, np.load(genome/'half_centered.npz') as half, np.load(genome/'broad_ridge_4.0.npz') as rr:
        jj=axis_map(ax['genes'],genes)
        fixed=half['fitness'][:,jj]-.5*rr['fitness'][:,jj]
        if np.max(np.ptp(fixed,axis=0))>1e-5:
            raise ValueError('Historical equal-blend intercept differs between organoids')
        bank['historical_half_centered']=fixed.mean(0,dtype=float)+.5*bank['raw_broad_ridge_4.0']
    path=study/'project_forecasts.npz'
    np.savez_compressed(path,genes=genes,ids=ids,methods=np.array(list(bank)),forecasts=np.array(list(bank.values()),dtype='f4'))
    (study/'project_seal.json').write_text(json.dumps(dict(sha256=digest(path),methods=list(bank),genes=len(genes),models=len(ids),
        utc=datetime.now(timezone.utc).isoformat(),query_sha256=digest(study/'query.npz')),indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['query','predict'])
    parser.add_argument('root',type=Path)
    args = parser.parse_args()
    {'query':query,'predict':build_forecasts}[args.action](args.root)
