"""Open and score the adherent screen outcomes after every competing forecast is sealed."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
from organoid_adherent_transfer import STUDY,SCREEN,MATRIX_URL,download,registry
from organoid_recipient_calibration_score import summarize
from organoid_trplet import digest
from organoid_trplet_score import axis_map


def verify_forecasts(study):
    manifest=json.loads((study/'global_seal.json').read_text())
    for name,value in manifest['files'].items():
        if digest(study/name)!=value:
            raise ValueError('Frozen forecast changed: '+name)
    return manifest


def acquire(root):
    study=root/'analyses'/STUDY
    verify_forecasts(study)
    samples=registry(root)
    features=json.loads((root/'source-archives'/SCREEN/'screen-features.json').read_text())
    y=download(root/'source-archives'/STUDY/'effects',samples.ScreenID.tolist(),features,MATRIX_URL)
    dst=study/'outcomes.npz'
    np.savez_compressed(dst,genes=np.array([v['label'] for v in features]),entrez=np.array([v['id'] for v in features]),
                        ids=samples.index.to_numpy(str),screens=samples.ScreenID.to_numpy(str),outcomes=y)
    info=dict(utc=datetime.now(timezone.utc).isoformat(),sha256=digest(dst),seal_sha256=digest(study/'global_seal.json'),
              genes=len(features),screen_count=len(samples))
    (study/'outcome_receipt.json').write_text(json.dumps(info,indent=2)+'\n')


def score(root):
    study=root/'analyses'/STUDY
    verify_forecasts(study)
    receipt=json.loads((study/'outcome_receipt.json').read_text())
    if receipt['sha256']!=digest(study/'outcomes.npz') or receipt['seal_sha256']!=digest(study/'global_seal.json'):
        raise ValueError('The opened screens do not match the global prediction freeze')
    registry_rows=registry(root)
    with np.load(study/'outcomes.npz') as z:
        true=z['outcomes'];symbols=z['genes'];ids=z['ids'];screens=z['screens']
    rows=registry_rows.loc[ids]
    if not np.array_equal(rows.ScreenID.to_numpy(),screens):
        raise ValueError('Open screen IDs and registered rows differ')
    full={}
    for stem in ('project','shared'):
        with np.load(study/(stem+'_forecasts.npz')) as bank:
            genes=bank['genes']; methods=bank['methods'].tolist()
            if not np.array_equal(ids,bank['ids']):raise ValueError('Forecast order does not match the held cultures')
            values=bank['forecasts'];y=true[:,axis_map(symbols,genes)]
        for label,mask in [('primary',rows.primary.to_numpy()),('all',np.ones(len(rows),bool))]:
            key=stem+'_'+label
            out=summarize(y[mask],methods,values[:,mask],rows.tissue.to_numpy()[mask],None,'conventional_plus_0.5')
            out['screen_ids']=screens[mask].tolist()
            out['best_methods']={m:sorted(methods,key=lambda k:out['methods'][k][m],reverse=m!='mae')[:5]
                                 for m in ['mae','specificity','within_tissue']}
            full[key]=out
        with np.load(study/'isozyme_forecasts.npz') as enzyme:
            if not np.array_equal(enzyme['ids'],ids):
                raise ValueError('Metabolic prediction identifiers differ')
            shared=np.isin(genes,enzyme['genes'])
            ec=axis_map(enzyme['genes'],genes[shared])
            emethods=enzyme['methods'].tolist()
            augmented=np.concatenate([values[:,:,shared],enzyme['forecasts'][:,:,ec]])
        for label,mask in [('primary',rows.primary.to_numpy()),('all',np.ones(len(rows),bool))]:
            key='isozyme_'+stem+'_'+label
            alternatives=methods+emethods
            out=summarize(y[mask][:,shared],alternatives,augmented[:,mask],rows.tissue.to_numpy()[mask],None,'own_RNA_and_Human2')
            out['screen_ids']=screens[mask].tolist()
            out['best_methods']={m:sorted(alternatives,key=lambda k:out['methods'][k][m],reverse=m!='mae')[:5]
                                 for m in ['mae','specificity','within_tissue']}
            full[key]=out
    (study/'scores.json').write_text(json.dumps(full,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['acquire','score'])
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    {'acquire':acquire,'score':score}[args.action](args.root)
