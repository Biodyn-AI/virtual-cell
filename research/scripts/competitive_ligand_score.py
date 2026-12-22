"""Compare sealed ligand curves to held trajectories and the original fitted Kemmer specialist."""
import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import roadrunner
from scipy.stats import spearmanr

from competitive_erbb import common_scale
from competitive_erbb_kemmer import member,setup,ZIP_SHA
from competitive_ligand import CLOCKS,LINES,MARKERS,TARGETS,assay,niepel,shape
from hms48_source import digest
from lineage_clock import load,save


LOCK='2ed1b261f8f2d01953c431ca09e26aecd8e6d5f1f65c950ad139d2bbb605bb59'


def specialist(path,relative_tolerance=1.e-8,absolute_tolerance=1.e-10):
    if digest(path)!=ZIP_SHA:raise ValueError('Unexpected published model')
    with ZipFile(path) as z:
        def rows(label):
            return list(csv.DictReader(io.StringIO(member(z,label)),delimiter='\t'))
        prm={r['parameterId']:float(r['nominalValue']) for r in rows('parameters_')}
        conditions={r['conditionId']:r for r in rows('experimentalCondition_')}
        observations=rows('measurementData')
        xml=member(z,'model_')
    outputs={};clocks=[0.,59.99]+[60.+t for t in CLOCKS]
    for line in LINES:
        for ligand in TARGETS:
            c=f'no_inhibitor_{line}_{ligand}'
            rr=roadrunner.RoadRunner(setup(xml,prm,conditions[c]))
            rr.integrator.relative_tolerance=relative_tolerance;rr.integrator.absolute_tolerance=absolute_tolerance;rr.integrator.maximum_num_steps=200000
            vals=np.asarray(rr.simulate(times=clocks,selections=['time','ligand','pERK','ppERK','pAKT']))
            if not (np.all(vals[:2,1]==0) and np.all(vals[3:,1]==1)):raise ValueError('Invalid ligand event')
            for marker,obs,kinetic in [('ERK','pERK_obs',vals[2:,2]+vals[2:,3]),('AKT_T308','pAKT_obs',vals[2:,4])]:
                relevant=[r for r in observations if r['simulationConditionId']==c and r['observableId']==obs]
                binding,={r['observableParameters'] for r in relevant}
                slope,offset=[prm[x] if x in prm else float(x) for x in binding.split(';')]
                outputs[line,ligand,marker]=slope*kinetic+offset
    return outputs


def raw_curves(path,marker,lig):
    columns={'ERK':'pERK1_pERK2_T202_Y204-CST_4370','AKT_T308':'pAKT_T308-CST_9275','AKT_S473':'pAKT_S473-CST_9271'}
    alias={'BTC':'BTC','TGF':'TGFA'}[lig]
    with path.open(encoding='latin1') as f:
        rows={(int(r['Replicate']),int(r['Time'])-60):float(r[columns[marker]])
              for r in csv.DictReader(f,delimiter=';') if r['Perturbation']=='none' and r['Ligand']==alias}
    return np.array([[rows[rep,t] for t in CLOCKS] for rep in (1,2,3)])


def score_targets(raw,locked):
    chem=raw/'PEtab_Kemmer2022.zip'; actual=assay(chem,True); km=specialist(chem)
    out={}
    for line in LINES:
        out[line]={}
        for marker in MARKERS:
            source=locked['Kemmer'][line][marker]
            observed=np.array([[actual[line,lig,marker][t] for t in CLOCKS] for lig in TARGETS])
            raw_obs=np.array([raw_curves(raw/f'Data-{line}.csv',marker,lig) for lig in TARGETS])
            cor={lig:float(spearmanr(observed[i],raw_obs[i].mean(axis=0)).statistic) for i,lig in enumerate(TARGETS)}
            opts={key:np.array([source[lig][key] for lig in TARGETS]) for key in source['BTC']}
            specialist_obs=np.array([km[line,lig,marker] for lig in TARGETS])
            opts['Kemmer_original_in_sample']=specialist_obs
            comparisons={}
            for k,v in opts.items():
                scores={}
                for scale,target,pred in [('primary_shape',shape(observed),shape(v)),
                                          ('raw_shape',shape(raw_obs.mean(axis=1)),shape(v)),
                                          ('joint_canonical',common_scale(observed),common_scale(v))]:
                    scores[scale]=np.mean(abs(pred[:,1:]-target[:,1:]),axis=1).tolist()
                scores['raw_per_rep']=[np.mean(abs(shape(v)[:,1:]-shape(raw_obs[:,rep])[:,1:]),axis=1).tolist() for rep in range(3)]
                comparisons[k]=scores
            details={'raw_to_canonical_spearman':cor,'canonical_values':observed.tolist(),
                     'raw_replicates':raw_obs.tolist(),'specialist_values':specialist_obs.tolist(),'errors':comparisons,
                     'specialist_log10_mae':np.mean(abs(np.log10(specialist_obs/observed)),axis=1).tolist()}
            if marker=='AKT_T308':
                details['also_raw_S473_spearman']={lig:float(spearmanr(observed[i],raw_curves(raw/f'Data-{line}.csv','AKT_S473',lig).mean(axis=0)).statistic) for i,lig in enumerate(TARGETS)}
            out[line][marker]=details
    return out


def score_hms(raw,locked):
    scores={}
    for study,lines in locked['Niepel'].items():
        values=niepel(raw,study,True)
        scores[study]={}
        for line,by_dose in lines.items():
            scores[study][line]={}
            for dose,methods in by_dose.items():
                keys=[(line,'BTC',int(dose),'ERK',t) for t in (10,30,90)]
                if not all(k in values for k in keys):continue
                target=np.r_[0.,[values[k] for k in keys]]
                err={k:float(np.mean(abs(shape(v)[1:]-shape(target)[1:]))) for k,v in methods.items()}
                scores[study][line][dose]={'observed_delta_over_baseline':target.tolist(),'shape_mae':err}
    return scores


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('raw','frozen','output'):p.add_argument(k,type=Path)
    a=p.parse_args()
    if digest(a.frozen)!=LOCK:p.error('Unexpected frozen forecasts')
    locked=load(a.frozen)
    save(a.output,{'forecasts_sha256':LOCK,'Kemmer':score_targets(a.raw,locked),'Niepel':score_hms(a.raw,locked)})
