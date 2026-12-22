"""Measure the frozen metabolic correction in the existing Broad and Sanger dome cohorts."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from fitness_transfer_v2_inputs import enzyme_supply
from organoid_adherent_transfer import STUDY, SCREEN
from organoid_fitness_score import patient_means
from organoid_recipient_calibration_score import summarize
from organoid_trplet_score import axis_map


def apply_fixed(root,expr,rna_genes,baseline):
    st=root/'analyses'; study=st/STUDY;fit=st/'2026-12-05-organoid-recipient-current36'
    rec=json.loads((study/'isozyme_seal.json').read_text())
    with np.load(study/'isozyme_forecasts.npz') as z: genes=z['genes']
    with np.load(fit/'portable_model.npz') as src:
        all_genes=src['rna_genes'];x=src['expression'].astype(float);nc=len(x)
        masks=np.isfinite(src['outcomes'][:,axis_map(src['genes'],genes)])
    ignored=json.loads((study/'query.json').read_text())['unmapped']
    keep=~np.isin(all_genes,ignored);rna=all_genes[keep]
    log_expr=np.vstack([x[:,keep], expr[:,axis_map(rna_genes,rna)]])
    shares,eligible=enzyme_supply(ET.parse(st/'2026-11-30-fitness-transfer/human2.xml').getroot(),rna,np.exp2(log_expr)-1)
    if not np.isin(genes,rna[eligible]).all():raise ValueError('Frozen OR-rule panel differs')
    cols=axis_map(rna,genes);own=log_expr[:,cols];fraction=shares[:,cols]
    shuffled=fraction[:,np.random.default_rng(515).permutation(len(genes))]
    bank={}
    for name,predictors in [('own_RNA',[own]),('Human2_share',[fraction]),('own_RNA_and_Human2',[own,fraction]),
                            ('own_RNA_and_shuffled_share',[own,shuffled])]:
        v=np.stack(predictors);center=np.nanmean(np.where(masks,v[:,:nc],np.nan),axis=1,keepdims=True)
        weights=np.asarray(rec['coefficients'][name])
        bank[name]=baseline-np.einsum('f,fig->ig',weights,v[:,nc:]-center)
    return bank


def retrospective(root):
    st=root/'analyses';fit=st/'2026-12-05-organoid-recipient-current36';study=st/STUDY
    with np.load(study/'isozyme_forecasts.npz') as z: genes=z['genes']
    with np.load(study/'query.npz') as q, np.load(study/'isozyme_forecasts.npz') as checked:
        original=dict(zip(checked['methods'],checked['forecasts']))
        audit=apply_fixed(root,np.log2(1+q['tpm']),q['genes'],original['unmodified_format_forecast'])
        for name,val in audit.items():np.testing.assert_allclose(val,original[name],atol=2e-6,rtol=0)

    report={};candidate='own_RNA_and_Human2'
    for lab in ('broad','sanger'):
        if lab=='broad':
            with np.load(fit/'all/forecast.npz') as b:
                ids0=b['units']; tissue=b['tissue'];j=axis_map(b['genes'],genes)
                bank=dict(zip(b['methods'],b['forecasts'][:,:,j]))
            with np.load(fit/'training.npz') as b:
                ids=b['held_models'];groups=b['groups'][axis_map(b['ids'],ids)];ids=ids[axis_map(groups,ids0)]
            with np.load(fit/'all/anchor_forecast.npz') as a:
                if not np.array_equal(a['units'],ids0):raise ValueError('Dome forecast row mismatch')
                bank.update(dict(zip(a['methods'],a['forecasts'][:,:,axis_map(a['genes'],genes)])))
            with np.load(st/'2026-11-30-organoid-assay/queries.npz') as q:
                rna_genes=q['genes'];expression=q['expr'][axis_map(q['ids'],ids)]
            with np.load(root/'source-archives'/SCREEN/'organoid_94_gene_effect.npz') as raw:
                y=raw['gene_effect'][np.ix_(axis_map(raw['model'],ids),axis_map(raw['symbol'],genes))]
            baseline=bank['anchor_433_fitted']; cohort={'strict43':ids!='ACH-003330','full44':np.ones(len(ids),bool)}
            donors=ids0
        else:
            native=st/'2026-11-30-organoid-fitness'
            with np.load(fit/'sanger_return_components_forecast.npz') as b:
                ids=b['ids'];tissue=b['tissue'];donors=b['patients'];j=axis_map(b['genes'],genes)
                bank=dict(zip(b['methods'],b['values'][:,:,j]))
            with np.load(native/'org_inputs.npz') as q:
                rna_genes=q['genes'];expression=q['expr'][axis_map(q['ids'],ids)]
                held_ids=q['ids'][q['held']]
            with np.load(native/'org_rna.npz') as old:ycols=axis_map(old['genes'],genes)
            y=np.load(native/'org_truth.npy')[np.ix_(axis_map(held_ids,ids),ycols)]
            bank['calibration_median']=bank['median']
            baseline=bank['equal_raw_centered_patient_mix'];cohort={'held46':np.ones(len(ids),bool)}
        bank['unmodified_format_forecast']=baseline
        bank.update(apply_fixed(root,expression,rna_genes,baseline))
        for name,keep in cohort.items():
            unique=np.unique(donors[keep])
            t=np.array([tissue[keep][donors[keep]==u][0] for u in unique])
            actual=patient_means(y[keep],donors[keep],unique)
            values=np.stack([patient_means(p[keep],donors[keep],unique) for p in bank.values()])
            scored=summarize(actual,list(bank),values,t,None,candidate)
            scored['best_methods']={m:sorted(bank,key=lambda k:scored['methods'][k][m],reverse=m!='mae')[:5] for m in ['mae','specificity','within_tissue']}
            report[lab+'_'+name]=scored
    (study/'isozyme_replication.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    retrospective(args.root)
