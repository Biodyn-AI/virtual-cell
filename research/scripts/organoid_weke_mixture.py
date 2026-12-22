"""Freeze a fixed equal average of two donor deviations around the historical 433-screen anchor."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from organoid_fitness_score import patient_means
from organoid_recipient_calibration import center_slope
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from organoid_weke_score import ADHERENT,CURRENT


def constituents(anchor,static,weke,center):
    anchored_weke=static + (weke-center)
    return dict(anchored_433=anchor,static_433=np.broadcast_to(static,anchor.shape),
                donor_clean_gene_effect_affine40=weke,anchored_weke_deviation=anchored_weke,
                equal_deviation_mixture=.5*(anchor+anchored_weke))


def save(file,ids,genes,anchor,static,weke,center):
    if len(set(ids))!=len(ids) or anchor.shape!=(len(ids),len(genes)):
        raise ValueError('Unexpected donor or gene alignment')
    values=constituents(anchor,static,weke,center)
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError('Incomplete frozen mixture or constituent')
    np.savez_compressed(file,ids=ids,genes=genes,methods=list(values),forecasts=np.stack(list(values.values())).astype('f4'),
                        historical_weke_center=center)


def publish_msk(candidate,forecast,receipt,seal):
    # Scoring a new replay directory must preserve the original MSK forecast time.
    # Check every array if distinct machine precision changes the archive hash.
    if forecast.is_file() and receipt.is_file():
        prior=json.loads(receipt.read_text())
        if digest(forecast)!=prior['msk_sha256'] or any(prior[k]!=seal[k] for k in ('training_sha256','msk_project_sha256','msk_native_sha256')):
            raise ValueError('Existing MSK freeze or its inputs changed')
        with np.load(forecast) as old,np.load(candidate) as new:
            if old.files!=new.files:
                raise ValueError('Different MSK mixture fields')
            for name in old.files:
                if old[name].dtype.kind=='f':
                    np.testing.assert_allclose(old[name],new[name],rtol=0,atol=2e-7,equal_nan=True)
                else:
                    np.testing.assert_array_equal(old[name],new[name])
        return
    if forecast.exists() and digest(forecast)!=seal['msk_sha256']:
        raise ValueError('An unsealed MSK forecast differs from this run')
    if not forecast.exists():
        from shutil import copyfile
        copyfile(candidate,forecast)
    receipt.write_text(json.dumps(seal,indent=2)+'\n')


def freeze(root,study):
    studies=root/'analyses'; current=studies/CURRENT; adh=studies/ADHERENT; msk=studies/'2026-12-05-msk-prostate'
    folder=study/'mixture';folder.mkdir(exist_ok=True,parents=True)
    spec=json.loads((current/'training.json').read_text())
    reference=json.loads((study/'forecast-seal.json').read_text())
    native=study/'native/native-forecasts.npz'; training=current/'training.npz'
    if (digest(native),digest(training),digest(study/'forecasts.npz'))!=(reference['native_sha256'],spec['train_sha256'],reference['forecast_sha256']):
        raise ValueError('Established historical fit or native WEKE source changed')
    if digest(current/'portable_anchor.npz')!=json.loads((current/'portable_model.json').read_text())['portable_anchor_sha256']:
        raise ValueError('Portable 433-screen levels changed')
    with np.load(native) as n, np.load(training) as t, np.load(current/'portable_anchor.npz') as a, np.load(study/'forecasts.npz') as previous:
        np.testing.assert_array_equal(n['original_ids'],n['donor_clean_ids'])
        raw=n['donor_clean_effect']; ids=n['ids']; raw_genes=n['genes'];by_panel={p:previous[k] for p,k in [('project','genes'),('shared','shared_genes')]}
        cal=t['cal_models']; rows=axis_map(ids,['broad/'+i for i in cal])
        groups=t['groups'][axis_map(t['ids'],cal)];units=np.array(spec['calibration_units']);train=t['train_y'];train_genes=t['genes']
        all_held=t['held_models'];stable=all_held[all_held!='ACH-003330'];broad_groups=t['groups'][axis_map(t['ids'],stable)]
        static_all=a['anchor_433'];static_genes=a['genes']
        check_project=previous['forecasts'][list(previous['methods']).index('donor_clean_gene_effect_affine40')]
        check_shared=previous['shared_forecasts'][list(previous['shared_methods']).index('donor_clean_gene_effect_affine40')]
        check_shared_ids=previous['shared_ids']
    ms_file=msk/'weke/native-forecasts.npz';ms_prior=msk/'project_forecasts.npz'
    if digest(ms_file)!=json.loads((msk/'weke/native-seal.json').read_text())['forecasts_sha256'] or digest(ms_prior)!=json.loads((msk/'project_seal.json').read_text())['forecast_sha256']:
        raise ValueError('MSK native or project predictions changed')
    with np.load(ms_file) as m:
        ms_raw=m['original_effect'];ms_genes=m['genes'];ms_ids=m['ids']
    registry=pd.read_csv(adh/'roster.csv').set_index('ModelID',verify_integrity=True)
    for panel,genes in by_panel.items():
        historical=patient_means(raw[rows][:,axis_map(raw_genes,genes)],groups,units)
        y=train[:,axis_map(train_genes,genes)]; static=static_all[axis_map(static_genes,genes)]
        q=raw[:,axis_map(raw_genes,genes)]
        predictions=center_slope(historical,y,q,40)
        center=patient_means(predictions[rows],groups,units).mean(axis=0)
        if panel=='project':
            np.testing.assert_array_equal(predictions.astype('f4'),check_project)
        else:
            np.testing.assert_array_equal(predictions[axis_map(ids,check_shared_ids)].astype('f4'),check_shared)
        with np.load(adh/(panel+'_forecasts.npz')) as b:
            labels=registry.loc[b['ids']];labels=labels[labels.primary];models=labels.index.to_numpy(str)
            r=axis_map(b['ids'],models);g=axis_map(b['genes'],genes);methods=b['methods'].tolist();p=b['forecasts']
            np.testing.assert_allclose(p[methods.index('static_433')][np.ix_(r,g)],np.broadcast_to(static,(len(r),len(g))),atol=1e-6,rtol=0)
            anchor=p[methods.index('anchored_433')][np.ix_(r,g)]
            save(folder/('adherent_'+panel+'.npz'),labels.PatientID.to_numpy(str),genes,anchor,static,
                 predictions[axis_map(ids,['adherent/'+i for i in models])],center)
        if panel=='shared':
            continue
        with np.load(ms_prior) as b:
            r=axis_map(b['ids'],ms_ids);g=axis_map(b['genes'],genes);methods=b['methods'].tolist();p=b['fitness']
            anchor=p[methods.index('anchored_433')][np.ix_(r,g)]
            np.testing.assert_allclose(p[methods.index('static_433')][np.ix_(r,g)],np.broadcast_to(static,anchor.shape),atol=1e-6,rtol=0)
            ms_effect=center_slope(historical,y,ms_raw[:,axis_map(ms_genes,genes)],40)
            keep=np.isfinite(ms_effect).all(axis=0)
            save(folder/'msk.npz',ms_ids,genes[keep],anchor[:,keep],static[keep],ms_effect[:,keep],center[keep])
        with np.load(current/'all/anchor_forecast.npz') as b:
            patients=b['units'][np.isin(b['units'],broad_groups)]
            r=axis_map(b['units'],patients);g=axis_map(b['genes'],genes)
            anchor=b['forecasts'][list(b['methods']).index('anchor_433_fitted')][np.ix_(r,g)]
            predicted=patient_means(predictions[axis_map(ids,['broad/'+i for i in stable])],broad_groups,patients)
            save(folder/'broad_dome.npz',patients,genes,anchor,static,predicted,center)
        with np.load(current/'sanger_return_forecast.npz') as b:
            models=b['ids'];groups_s=b['patients'];patients=np.unique(groups_s);g=axis_map(b['genes'],genes)
            anchor=patient_means(b['values'][list(b['methods']).index('broad_anchored_433')][:,g],groups_s,patients)
            predicted=patient_means(predictions[axis_map(ids,['sanger/'+i for i in models])],groups_s,patients)
            save(folder/'sanger.npz',patients,genes,anchor,static,predicted,center)
    seal=dict(utc=datetime.now(timezone.utc).isoformat(),source_forecast_sha256=reference['forecast_sha256'],
              training_sha256=spec['train_sha256'],donors=units.tolist(),mix_weight=.5,
              files={p.name:digest(p) for p in sorted(folder.glob('*.npz'))},
              msk_sha256=digest(folder/'msk.npz'),msk_project_sha256=digest(ms_prior),msk_native_sha256=digest(ms_file))
    (folder/'seal.json').write_text(json.dumps(seal,indent=2)+'\n')
    publish_msk(folder/'msk.npz',msk/'weke/fixed_mixture.npz',msk/'weke/fixed_mixture_seal.json',seal)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('study',type=Path)
    freeze(**vars(parser.parse_args()))
