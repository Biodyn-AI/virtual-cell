"""Compare source translation markers and test the assayed total-eIF4E sensitivity."""
import argparse
import csv
import io
import json
import math
from pathlib import Path

import numpy as np


def release_bound(protein_fold,rna_fold,lag,control_free,treated_free,treated_total,assay_adjusted_total,km):
    from audit_myc_initiation_capacity import initiation_ceiling
    quantities=(protein_fold,rna_fold,lag,control_free,treated_free,treated_total,assay_adjusted_total,km)
    if not all(math.isfinite(v) and v>0 for v in quantities) or treated_free>treated_total:
        raise ValueError('Invalid finite EIF4E input')
    control_saturation=control_free/(km+control_free)
    needed=protein_fold*control_saturation/(rna_fold*lag)
    adjusted=initiation_ceiling(control_free,assay_adjusted_total,km,rna_fold,protein_fold,lag)
    return dict(required_saturation=needed,required_free_EIF4E_nM=km*needed/(1-needed) if needed<1 else None,
                current_free_EIF4E_nM=treated_free,modeled_total_EIF4E_nM=treated_total,
                measured_fold_scaled_total_EIF4E_nM=assay_adjusted_total,
                max_protein_fold_with_measured_total_fold=adjusted['maximum_conditional_protein_fold'])


def compute():
    from simulate_myc_protein_kinetics import ROOT, make_rhs, selected_model, integrate
    from vhcell.ieg_protein import read_observables
    from vhcell.preincubation import preincubate, add_ligand_bolus
    from score_myc_late_rna import BALANCE
    balance=json.loads(BALANCE.read_bytes())
    rna=json.loads((ROOT/'results/myc_late_rna_evaluation.json').read_bytes())
    rppa=json.loads((ROOT/'results/myc_rppa_arm_drift.json').read_bytes())
    parent=json.loads((ROOT/'results/myc_initiation_capacity.json').read_bytes())
    sbml,rhs=make_rhs(selected_model(),'current')
    table=list(csv.DictReader(io.StringIO(read_observables(ROOT/'data/sparced/input_files/Observables.txt')),delimiter='\t'))
    reporters={k:{r['']:float(r[k]) for r in table if float(r[k])>0} for k in ('EIF4E','EIF4EBP1','GSK3b')}
    if reporters['EIF4E']!={'EIF4E':1.,'EIF4EBP1_EIF4E':1.,'EIF4E_mT':1.}:
        raise ValueError('Unexpected EIF4E inventory')
    for members in reporters.values():
        if any(rhs.roadrunner.model.getFloatingSpeciesIds().count(n)!=1 for n in members):
            raise ValueError('Missing source observer species')
    # All constituents of these three native sum observers are cytoplasmic.
    import xml.etree.ElementTree as ET
    source=ET.fromstring(sbml)
    locations={r.get('id'):r.get('compartment') for r in source.iterfind('.//{*}species')}
    if not all(locations[n]=='Cytoplasm' for members in reporters.values() for n in members):
        raise ValueError('Incompatible concentrations across compartments')
    prep=preincubate(rhs,18*3600.,rtol=1e-9,atol=1e-12).y[:,-1]
    arms={}
    minutes=np.array([0,1440,2880])
    for a,dose in [('PBS',0.),('EGF',1.56)]:
        sol=integrate(rhs,add_ligand_bolus(rhs.species,prep,'E',dose),minutes,1e-9)
        state=sol.sol(minutes[1:]*60.)
        arms[a]={k:sum(weight*state[rhs.species.index(n)] for n,weight in members.items()).tolist() for k,members in reporters.items()}
        for n in ('EIF4E','pEIF4EBP1','pGSK3b'):
            arms[a][n+'_free']=state[rhs.species.index(n)].tolist()
        if not np.allclose(arms[a]['EIF4E_free'],[r['eif4e_free_nM'] for r in balance['arms_with_time_zero'][a][-2:]],rtol=1e-9):
            raise ValueError('Matched free-EIF4E replay failed')
    results={}
    for label,rows in rna['groups'].items():
        results[label]=[]
        for i,row in enumerate(rows):
            previous=parent['hours'][str(row['hour'])]
            if not math.isclose(previous['treated_total_nM'],arms['EGF']['EIF4E'][i],rel_tol=1e-8):
                raise ValueError('Prior capacity reference could not be reproduced')
            assay_total=arms['PBS']['EIF4E'][i]*2**rppa['antibody_rows']['eIF4E']['log2_contrast'][-2+i]
            results[label].append(release_bound(row['protein_fold'],row['RNA_fold'],balance['matched'][-2+i]['dynamic_lag_fold'],
                arms['PBS']['EIF4E_free'][i],arms['EGF']['EIF4E_free'][i],arms['EGF']['EIF4E'][i],assay_total,rhs.roadrunner['k102_2']))
    markers={}
    for p,total in [('pEIF4EBP1_free','EIF4EBP1'),('pGSK3b_free','GSK3b')]:
        markers[p+'_over_total_treated_vs_vehicle']=[
            (arms['EGF'][p][i]/arms['EGF'][total][i])/(arms['PBS'][p][i]/arms['PBS'][total][i]) for i in (0,1)]
    return dict(hours=[24,48],Km_nM=rhs.roadrunner['k102_2'],source_observers=reporters,arms_nM=arms,
                limits=results,modeled_markers=markers,
                scope='Conditional late steady-state approximation with measured RNA, model turnover and model dynamic lag. Adjusted-total sensitivity scales modeled PBS total by observed total-eIF4E antibody fold.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    out=compute()
    with args.out.open('x') as stream:json.dump(out,stream,allow_nan=False,separators=(',',':'));stream.write('\n')
