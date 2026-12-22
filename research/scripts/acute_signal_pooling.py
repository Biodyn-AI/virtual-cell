"""Fit ligand-specific ERK/AKT forecasts with dose and time slopes partially shared."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import mean
import warnings

import numpy as np

from acute_signal_transfer import MARKERS, NORMAL, TIMES, features, read_inputs


def surfaces(x, y, targets):
    """Impute and scale using donors, then test sharing of slopes across conditions."""
    x, y, targets = (np.asarray(v,dtype=float) for v in (x,y,targets))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',category=RuntimeWarning)
        medians=np.nan_to_num(np.nanmedian(x,axis=0))
    x=np.where(np.isfinite(x),x,medians)
    target=np.where(np.isfinite(targets),targets,medians)
    center,scale=x.mean(axis=0),x.std(axis=0)
    scale[scale<1e-9]=1.
    x=(x-center)/scale
    target=(target-center)/scale
    # The singular vectors are shared across the four penalties and all six outcomes.
    left,singular,right=np.linalg.svd(x,full_matrices=False)
    coordinates=target @ right.T
    intercept=y.mean(axis=0)
    projection=left.T @ (y-intercept)
    fits={}
    for penalty in (1,4,16,64):
        effects=(coordinates*(singular/(singular**2+penalty))) @ projection
        shared=effects.mean(axis=1,keepdims=True)
        for fraction in (0.,.5,1.):
            fits[penalty,fraction]=intercept+fraction*shared+(1-fraction)*effects
    return fits


def fit_omission(matrices, observed, recipient, donors):
    fits={}
    validation={}
    options={}
    for label,matrix in matrices.items():
        errors={}
        for held in donors:
            train=[d for d in donors if d!=held]
            for setting,prediction in surfaces(matrix[train],observed[train],matrix[[held]]).items():
                error=np.mean(abs(prediction[0]-observed[held]))
                errors[setting]=errors.get(setting,0.)+float(error)/len(donors)
        setting=min(errors,key=errors.get)
        fits[label]=surfaces(matrix[donors],observed[donors],matrix[[recipient]])[setting][0].tolist()
        validation[label]=errors[setting]
        options[label]=list(setting)
    best=min(validation,key=validation.get)
    return {'scores':{**fits,'donor_chosen':fits[best],
                      'equal_combination':np.mean(list(fits.values()),axis=0).tolist()},
            'options':options,'donor_choice':best,'inner_mae':validation}


def evaluate(directory):
    basal,subtypes,receptors,datasets=read_inputs(directory)
    report={}
    for assay,(observed,controls) in datasets.items():
        rows=[]
        for ligand,family in receptors.items():
            for marker in MARKERS:
                conditions=[(ligand,d,t,marker) for d in (1,100) for t in TIMES]
                cells=sorted(c for c,v in observed.items() if all(k in v for k in conditions))
                matrix={}
                for model,fields in [('basal',[]), ('receptor',[*family,'Akt' if marker=='pAkt' else 'ERK']),
                                     ('all_basal',sorted(next(iter(basal.values()))))]:
                    matrix[model]=np.array([features(c,marker,controls,basal,subtypes,fields,[]) for c in cells],dtype=float)
                y=np.array([[observed[c][k] for k in conditions] for c in cells])
                for i,c in enumerate(cells):
                    for split in (('leave_cell','omit_normal') if c in NORMAL else ('leave_cell',)):
                        donors=[j for j,d in enumerate(cells) if j!=i and (split=='leave_cell' or d not in NORMAL)]
                        fit=fit_omission(matrix,y,i,donors)
                        errors={m:float(np.mean(abs(y[i]-v))) for m,v in fit['scores'].items()}
                        rows.append(dict(cell=c,marker=marker,ligand=ligand,split=split,donor_count=len(donors),
                                         six_clock_dose_MAE=errors,**fit))
        summary={}
        for label,select in [('all_cells',lambda r:r['split']=='leave_cell'),
                             ('MCF10A',lambda r:r['cell']=='MCF 10A' and r['split']=='leave_cell'),
                             ('MCF10A_without_normal_donors',lambda r:r['cell']=='MCF 10A' and r['split']=='omit_normal'),
                             ('four_normals_omitted',lambda r:r['split']=='omit_normal')]:
            selected=[r for r in rows if select(r)]
            by_marker={marker:{m:mean(r['six_clock_dose_MAE'][m] for r in selected if r['marker']==marker)
                               for m in selected[0]['scores']} for marker in MARKERS}
            summary[label]={'observations':6*len(selected),'by_marker':by_marker,
                            'MAE':{m:mean(v[m] for v in by_marker.values()) for m in selected[0]['scores']}}
        report[assay]={'summary':summary,'rows':rows}
    return report


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source_dir',type=Path)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    report=evaluate(args.source_dir)
    args.output.write_bytes(gzip.compress(json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),mtime=0))
