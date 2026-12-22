"""Evaluate source-clean and previous-measurement budgets on the registered illustrative targets."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from organoid_fitness_score import patient_means
from organoid_fitness_published import calibrate
from organoid_tissue_response_score import checked, example_truth, gene_summary
from organoid_trplet_score import aligned, axis_map, forecast_file


def compare(studies,src,out):
    base=studies/'2026-12-05-organoid-deviations'
    with checked(base,'marker',base/'marker_seal.json') as marker,checked(base,'tissue',base/'tissue_seal.json') as tissue:
        ids=tissue['ids'];tissue_labels=tissue['tissues'];all_genes=tissue['example_genes']
        if not np.array_equal(marker['genes'],all_genes) or not np.array_equal(marker['ids'],ids):
            raise ValueError('Illustrative panel differs across project releases')
        original={n:v for n,v in zip(tissue['methods'],tissue['examples'])}
        original.update({'marker_'+n:v for n,v in zip(marker['methods'],marker['forecasts'])})
    with np.load(studies/'2026-11-30-organoid-published/bridge.npz') as bb:
        selected=bb['br_ids'];groups=bb['br_group'];known=bb['br_known']
    rows=axis_map(ids,selected);tissue_labels=tissue_labels[rows]
    meta=pd.read_csv(src/'screen_metadata.csv')
    reg=meta[meta.IsNextGen & meta.PassesQC & meta.ScreenType.eq('3DO')].set_index('ModelID')
    if not reg.index.is_unique:raise ValueError('Ambiguous native screen')
    observed=example_truth(src,reg.loc[selected,'ScreenID'].tolist(),all_genes)
    with np.load(studies/'2026-11-30-organoid-fitness/org_inputs.npz') as sanger, np.load(
            studies/'2026-11-30-organoid-assay/priors.npz') as transfer:
        eligible=np.isin(sanger['patient'][~sanger['held']],transfer['org_patients'])
        dev_ids=sanger['ids'][~sanger['held']][eligible]
        dev_genes=sanger['genes']
        dev_fitness=sanger['y'][eligible]
    model={}
    for path,key in [(out,'trplet'),(out/'scrubbed','clean_refit_author_settings'),(out/'fixed','clean_fixed_rbf')]:
        gg,_,ii,pp=forecast_file(path,'named')
        model[key]=(gg,aligned(pp,ii,gg,selected,gg))
        model[key+'_sanger_calibration']=(gg,calibrate(aligned(pp,ii,gg,dev_ids,gg),
            dev_fitness[:,axis_map(dev_genes,gg)],model[key][1]))
    gg,_,ii,pp=forecast_file(out,'equal_training')
    model['sanger_same_training_rbf']=(all_genes,aligned(pp,ii,gg,selected,all_genes))
    with np.load(out/'historical_same_model.npz') as b:
        hrows=np.isin(selected,b['ids']);hg=b['genes']
        hh=aligned(b['fitness'],b['ids'],hg,selected[hrows],all_genes)
        hist=np.full((len(selected),len(all_genes)),np.nan);hist[hrows]=hh
    coverage=json.loads((out/'coverage.json').read_text())
    exposed=np.isin(selected,coverage['identified_source_exposure'])
    cols=['all84','history_present','no_identified_source_model_or_donor','documented_donors']
    masks=[np.ones(len(rows),bool),hrows,~exposed,known]
    report={}
    for key,filter_ids in zip(cols,masks):
        subsets={}
        for panel,use_genes in [('canonical_supported',np.isin(all_genes,model['trplet'][0])),('all_named',np.ones(len(all_genes),bool))]:
            genes=all_genes[use_genes]
            unit=groups[filter_ids];units=sorted(set(unit))
            actual=patient_means(observed[filter_ids][:,use_genes],unit,units)
            labels=np.array([tissue_labels[filter_ids][unit==group][0] for group in units])
            methods={n:patient_means(v[rows][filter_ids][:,use_genes],unit,units) for n,v in original.items()}
            for n,(gg,pp) in model.items():
                if set(genes)<=set(gg):
                    methods[n]=patient_means(pp[filter_ids][:,axis_map(gg,genes)],unit,units)
            if np.all(hrows[filter_ids]):
                methods['historical_same_cell_23Q2_reference']=patient_means(hist[filter_ids][:,use_genes],unit,units)
            stats={n:gene_summary(actual,v,labels) for n,v in methods.items()}
            e=np.isfinite(actual).sum(0)>=5
            w=np.random.default_rng(519).multinomial(len(units),[1/len(units)]*len(units),4000)
            den=w@np.isfinite(actual[:,e]);valid=np.all(den>0,axis=1)
            mae={n:((w[valid]@np.nan_to_num(abs(v[:,e]-actual[:,e])))/den[valid]).mean(1) for n,v in methods.items()}
            # Compare only forecasts whose source training omitted the tested models.
            admissible=[n for n in methods if not n.startswith('marker_calibrated_') and n not in ['historical_same_cell_23Q2_reference']]
            if exposed[filter_ids].any():
                admissible=[n for n in admissible if not n.startswith(('trplet','clean_refit_author_settings'))]
            gains={}
            for n in ('marker_marker_ensemble','trplet','clean_fixed_rbf'):
                if n not in mae:continue
                rival=[v for v in admissible if v!=n]
                d=np.min([mae[k] for k in rival],axis=0)-mae[n]
                gains[n]=np.quantile(d,[.025,.975]).tolist()
            subsets[panel]=dict(genes=genes.tolist(),methods=stats,eligible_rivals=admissible,
                                macro_mae_gain_95=gains,observed_samples_per_gene=np.isfinite(actual).sum(0).tolist())
        report[key]=dict(samples=selected[filter_ids].tolist(),models=int(filter_ids.sum()),units=len(set(groups[filter_ids])),sets=subsets)
    return report


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ['studies','source','folder']:ap.add_argument(n,type=Path)
    a=ap.parse_args()
    (a.folder/'figure_scores.json').write_text(json.dumps(compare(a.studies,a.source,a.folder),indent=2,allow_nan=False)+'\n')
