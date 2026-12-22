"""Freeze basal-RNA forecasts for the untreated gastric organoid CRISPRi screen."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from f147t_colon_forecast import expression_axis
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from predict_organoid_adherent import FIT
from predict_organoid_recipient_calibration import components

STUDY = '2026-12-05-fresh-organoid-gastric'
RNA = (('sgcontrol_fpkm.tsv.gz', 'RNA_sgControl', 'GSM8593258'),
       ('vector_control_fpkm.tsv.gz', 'RNA_Contorl', 'GSM8593256'))
ASSAYS = ['41467_2025_62818_MOESM3_ESM.xlsx', '41467_2025_62818_MOESM6_ESM.xlsx']


def fpkm_to_tpm(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or values.min() < 0 or values.sum() <= 0:
        raise ValueError('A complete FPKM profile must be finite, nonnegative and have positive total')
    return values * (1e6 / values.sum())


def gate_negative_fitness(effects, tpm):
    effects, tpm = np.asarray(effects), np.asarray(tpm)
    if effects.shape != tpm.shape or not np.isfinite(effects).all() or not np.isfinite(tpm).all() or (tpm < 0).any():
        raise ValueError('Each finite forecast needs a corresponding nonnegative TPM')
    return np.maximum(effects, 0) + np.minimum(effects, 0) * tpm / (1 + tpm)


def before_outcomes(source, study):
    if any((source / name).exists() for name in ASSAYS) or (study/'global_seal.json').exists():
        raise ValueError('This freeze already has a global seal or target screen outcomes')


def prepare(root):
    analyses = root / 'analyses'
    study, source = analyses / STUDY, root / 'source-archives' / STUDY
    study.mkdir(parents=True, exist_ok=True)
    before_outcomes(source, study)
    if (study/'query.npz').exists():
        raise ValueError('The RNA query already exists')
    with np.load(analyses/'2026-11-30-organoid-fitness/org_inputs.npz') as prior:
        genes = prior['genes']; median = np.exp2(np.median(prior['expr'][~prior['held']], axis=0).astype(float)) - 1
    annotation = pd.read_csv(root/'source-archives/organoid-fitness-published/Homo_sapiens.gene_info.gz',
                             sep='\t', usecols=['Symbol','Synonyms','dbXrefs'])
    profiles, records = [], []
    for filename, column, identifier in RNA:
        frame = pd.read_csv(source / filename, sep='\t', usecols=['gene_name','gene_id',column])
        tpm = fpkm_to_tpm(frame[column])
        matched, provenance = expression_axis(genes, frame.gene_name.fillna('').tolist(), frame.gene_id.str.split('.').str[0], annotation)
        covered = matched >= 0
        if covered.mean() < .9:
            raise ValueError(f'Only {covered.mean():.3f} of the original RNA axis could be matched')
        profile = median.copy(); profile[covered] = tpm[matched[covered]]
        profiles.append(profile)
        records.append(dict(id=identifier, file=filename, sha256=digest(source/filename), column=column,
                            fpkm_sum=float(frame[column].sum()), rows=len(frame), measured=int(covered.sum()),
                            mapping={k:int(np.sum(provenance==k)) for k in np.unique(provenance)},
                            absent=genes[~covered].tolist()))
    ids = np.array([info['id'] for info in records]); query = study/'query.npz'
    np.savez_compressed(query, genes=genes, tpm=np.stack(profiles), ids=ids, tissues=np.repeat('Stomach',len(ids)))
    (study/'query.json').write_text(json.dumps(dict(records=records, features=len(genes),sha256=digest(query)),indent=2)+'\n')


def freeze(root):
    analyses = root/'analyses'; study=analyses/STUDY; source=root/'source-archives'/STUDY
    before_outcomes(source,study)
    write_empirical(analyses,study,'Stomach')


def write_empirical(analyses, study, tissue):
    if (study/'empirical.npz').exists():
        raise ValueError('The numerical prediction archive already exists')
    with np.load(study/'query.npz') as query:
        genes, bank, names, weights, bins, receipt = components(analyses,analyses/FIT,query)
        ids=query['ids']; tpm=query['tpm'][:,axis_map(query['genes'],genes)]
        registered = np.einsum('gm,mig->ig',weights[bins],np.stack([bank[n] for n in names])).astype('f4')
    anchor = analyses/FIT/'portable_anchor.npz'
    if digest(anchor) != receipt['portable_anchor_sha256']:
        raise ValueError('The historical calibrated model differs from its fitted receipt')
    with np.load(anchor) as fit:
        np.testing.assert_array_equal(fit['genes'],genes)
        bank['registered'] = registered
        bank['anchored_433'] = fit['anchor_433'] + fit['weight_433']*(registered-fit['center'])
        bank['static_433'] = np.broadcast_to(fit['anchor_433'],registered.shape)
    bank['negative_own_log_tpm'] = -np.log2(1+tpm)
    bank['anchored_433_expression_gate'] = gate_negative_fitness(bank['anchored_433'], tpm)
    with np.load(analyses/'2026-11-30-organoid-assay/priors.npz') as priors:
        cols=axis_map(priors['genes'],genes)
        for group,effects,tissues in [('conventional',priors['ly'],priors['lt']),('organoid',priors['oy'],priors['ot'])]:
            for context, rows in [('all',np.ones(len(tissues),bool)),(tissue.lower().replace('/','_'),tissues==tissue)]:
                if np.any(rows):
                    for stat, rule in [('mean',np.mean),('median',np.median)]:
                        average=rule(effects[np.ix_(rows,cols)],axis=0)
                        bank[f'{group}_{context}_{stat}'] = np.broadcast_to(average,registered.shape)
    np.savez_compressed(study/'empirical.npz',genes=genes,methods=list(bank),ids=ids,values=np.stack(list(bank.values())).astype('f4'))


def seal(root):
    study=root/'analyses'/STUDY; source=root/'source-archives'/STUDY
    before_outcomes(source,study)
    files=['query.npz','empirical.npz','weke/native-forecasts.npz','trplet/canonical/new_organoid_predictions.npz','nomination_fresh_gastric.npz']
    checksums={name:digest(study/name) for name in files}
    for path in files[1:]:
        with np.load(study/path) as bank:
            np.testing.assert_array_equal(bank['ids'],[r[2] for r in RNA])
    for archive,receipt,key in [(files[2],'weke/native-seal.json','forecasts_sha256'),(files[3],'trplet/canonical/new_organoid_seal.json','forecast_sha256')]:
        if json.loads((study/receipt).read_text())[key]!=checksums[archive]: raise ValueError('Published predictor file has changed')
    nomination=json.loads((study/'nomination_fresh_gastric.json').read_text())
    if nomination['sha256']!=checksums[files[-1]] or nomination['query_sha256']!=checksums['query.npz']:
        raise ValueError('The nomination forecast or its RNA differs from its independent seal')
    record=dict(utc=datetime.now(timezone.utc).isoformat(),files=checksums,known_public_facts='published design and summary counts; no screen tables opened',
                protocol_sha256=digest(Path(__file__).resolve().parents[1]/'docs/fresh_organoid_gastric_plan.md'))
    (study/'global_seal.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','freeze','seal']);p.add_argument('root',type=Path)
    args=p.parse_args();{'prepare':prepare,'freeze':freeze,'seal':seal}[args.stage](args.root)
