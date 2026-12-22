"""Quantify the maximum MYC response attainable by freeing the modeled EIF4E stock."""
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET


def initiation_ceiling(free_vehicle, total_treated, km, rna_fold, protein_fold, lag):
    """Conditional late-time bound using an observed RNA ratio and modeled protein lag."""
    if not all(math.isfinite(x) and x>0 for x in (free_vehicle,total_treated,km,rna_fold,protein_fold,lag)):
        raise ValueError('Positive finite stocks, half-saturation and folds required')
    availability=(total_treated/(km+total_treated))/(free_vehicle/(km+free_vehicle))
    maximum=rna_fold*availability*lag
    return dict(maximum_saturation_fold=availability,maximum_conditional_protein_fold=maximum,
                residual_protein_factor=protein_fold/maximum)


def main():
    import numpy as np
    from forecast_myc_late_balance import protein_from_births
    from simulate_myc_protein_kinetics import (ROOT, AVOGADRO, NUCLEUS_L, CYTOPLASM_L, integrate,
                                               make_rhs, selected_model)
    from vhcell.ieg_protein import read_observables
    from vhcell.preincubation import add_ligand_bolus, preincubate

    sbml,rhs=make_rhs(selected_model(),'current')
    table=read_observables(ROOT/'data/sparced/input_files/Observables.txt')
    terms={r['']:float(r['EIF4E']) for r in csv.DictReader(io.StringIO(table),delimiter='\t') if float(r['EIF4E'])}
    compartments={s.get('id'):s.get('compartment') for s in ET.fromstring(sbml).iterfind('.//{*}species')}
    if (terms!={'EIF4E':1.,'EIF4EBP1_EIF4E':1.,'EIF4E_mT':1.}
            or any(compartments[n]!='Cytoplasm' for n in terms)):
        raise ValueError('Source EIF4E moiety definition or compartment changed')
    indices=[rhs.species.index(n) for n in terms]
    free=rhs.species.index('EIF4E')
    rna=rhs.species.index('m_MYC')
    prot=rhs.species.index('cMyc')
    km=float(rhs.roadrunner['k102_2'])
    k=float(rhs.roadrunner['k102_1'])*CYTOPLASM_L*1e-9*AVOGADRO
    degradation=float(rhs.roadrunner['k226'])*CYTOPLASM_L/NUCLEUS_L
    base=ROOT/'results/myc_late_balance_forecast.json'
    check=json.loads(base.read_bytes())
    obs_file=ROOT/'results/myc_late_rna_evaluation.json'
    obs=json.loads(obs_file.read_bytes())['groups']
    output={}
    for grade in [1e-9,1e-11]:
        pre=preincubate(rhs,18*3600.,rtol=grade,atol=1e-14).y[:,-1]
        trajectories={name:integrate(rhs,add_ligand_bolus(rhs.species,pre,'E',d),np.array([0,1440,2880]),grade)
                      for name,d in [('EGF',1.56),('PBS',0.)]}

        def freed_birth(t):
            # Give native translation access to every EIF4E moiety, including those actually bound to mRNA.
            # Holding the recorded RNA and total factor trajectories fixed bounds the *direct* initiation term.
            state=trajectories['EGF'].sol(t)
            total=sum(state[i] for i in indices)
            return k*state[rna]*total/(km+total)
        for hour in (24,48):
            t=hour*3600.
            control=trajectories['PBS'].sol(t)
            exposure=trajectories['EGF'].sol(t)
            total=float(sum(exposure[i] for i in indices))
            estimated=protein_from_births(pre[prot]*NUCLEUS_L*1e-9*AVOGADRO,freed_birth,t,degradation)
            ceiling=estimated/(control[prot]*NUCLEUS_L*1e-9*AVOGADRO)
            point=check['matched'][check['hours'].index(hour)]
            if not math.isclose(exposure[prot]/control[prot],point['protein_fold'],rel_tol=1e-7):
                raise ValueError('Reference protein trajectory replay failed')
            if grade==1e-9:
                output[hour]={'coarse_native_RNA_dynamic_ceiling':ceiling}
                continue
            if not math.isclose(ceiling,output[hour]['coarse_native_RNA_dynamic_ceiling'],rel_tol=1e-7):
                raise ValueError('Full-history capacity bound failed precision check')
            assays={}
            for cohort,rows in obs.items():
                sample,=[v for v in rows if v['hour']==hour]
                assays[cohort]=initiation_ceiling(control[free],total,km,sample['RNA_fold'],sample['protein_fold'],
                                                  point['dynamic_lag_fold'])
            output[hour].update(vehicle_free_nM=float(control[free]),treated_free_nM=float(exposure[free]),
                                treated_total_nM=total,maximum_native_RNA_dynamic_protein_fold=ceiling,assays=assays)
    document=dict(selected_sbml_sha256=sha256(sbml.encode()).hexdigest(),forms=terms,Km_nM=km,
                  source_RNA_and_protein_sha256=sha256(obs_file.read_bytes()).hexdigest(),hours=output)
    with Path(sys.argv[1]).open('x') as f:
        json.dump(document,f,separators=(',',':'),allow_nan=False);f.write('\n')


if __name__=='__main__':
    main()
