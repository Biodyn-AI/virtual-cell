"""Freeze the whole-protein and phospho EIF4EBP1 forecasts for the Feng EGF panels."""
import argparse
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from fit_erk_rna_response import ROOT,solve
from forecast_eif4ebp1_capillary import abundances
from native_rna_coverage import write
from predict_egf_glycolysis import scaled
from vhcell.ieg_protein import read_observables,protein_observers,protein_trace
from vhcell.preincubation import preincubate,add_ligand_bolus
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS


DOSES_NG_ML = [0.,.03,.1,.3,1.,3.,10.,30.,100.]
MINUTES = [0.,2.,4.,8.,12.]
GENES = 'EIF4EBP1,MYC,ATR,GRB2,FOS'


def relative_stocks(treatment,control):
    curves = {'own_T0':{},'matched_untreated':{}}
    if treatment.keys()!=control.keys():
        raise ValueError('Control and treatment stocks differ')
    for name,values in treatment.items():
        treated,reference = np.asarray(values,float),np.asarray(control[name],float)
        if (reference.ndim!=1 or reference.size<2 or treated.shape!=reference.shape or not np.isfinite([treated,reference]).all()
                or min(reference)<=0 or min(treated)<=0 or treated[0]!=reference[0]):
            raise ValueError('Invalid baseline or positive whole-protein observations')
        curves['own_T0'][name] = (treated/reference[0]).tolist()
        curves['matched_untreated'][name] = (treated/reference).tolist()
    return curves


def run(source,model_sha,preparation):
    model = source.read_text()
    if sha256(model.encode()).hexdigest()!=model_sha:
        raise ValueError('Model differs from signed identity')
    ligand = dict.fromkeys(LIGANDS,0.)
    if preparation=='published':
        ligand.update(E=3.12,INS=1e7/5807.57)
    elif preparation!='zero':
        raise ValueError('Unknown growth preparation')
    rhs = ConcentrationRHS(model,ligand)
    xml = ET.fromstring(model)
    volumes = {s.get('id'):float(s.get('size')) for s in xml.iterfind('.//{*}compartment')}
    locations = {s.get('id'):s.get('compartment') for s in xml.iterfind('.//{*}species')}
    table = read_observables(ROOT/'data/sparced/input_files/Observables.txt')
    pools = protein_observers(table,GENES,rhs.species,locations,volumes)
    index = rhs.species.index('pEIF4EBP1')
    for tolerance in (1e-9,1e-11):
        prepared = preincubate(rhs,24*3600,rtol=tolerance,atol=1e-14).y[:,-1]
        states = {}
        for dose in DOSES_NG_ML:
            initial = add_ligand_bolus(rhs.species,prepared,'E',dose*.156)
            states[dose] = solve(rhs,initial,MINUTES,tolerance).y
        if tolerance==1e-9:
            standard,standard_prepared = states,prepared
        else:
            precision = {str(dose):scaled(np,standard[dose],y,1e-9) for dose,y in states.items()}
            precision['preparation'] = scaled(np,standard_prepared,prepared,1e-9)
            if max(precision.values())>1:
                raise ValueError('Numerical tolerance check failed '+str(precision))
    quantities = {}
    for dose,y in states.items():
        profile = {g:obs['nmol'] for g,obs in protein_trace(y,pools).items()}
        phospho = abundances(y,{'EIF4EBP1':pools['EIF4EBP1']},index)
        profile.update(phosphorylated_fraction=phospho['phosphorylated_fraction'],phosphorylated_amount=phospho['phosphorylated_nmol'])
        quantities[dose] = profile
    return dict(sbml_sha256=model_sha,preparation=preparation,protocol_sha256=sha256((ROOT/'docs/EIF4EBP1_FENG_PROTOCOL.md').read_bytes()).hexdigest(),
                doses_ng_ml=DOSES_NG_ML,minutes=MINUTES,state_count=len(rhs.species),all_state_precision=precision,
                initial_ligands_nM=ligand,prepared_ligands_nM={g:float(prepared[rhs.species.index(g)]) for g in LIGANDS},
                amounts_nmol_or_fraction=quantities,folds={dose:relative_stocks(quantities[dose],quantities[0.]) for dose in DOSES_NG_ML})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sbml',type=Path,required=True)
    parser.add_argument('--sha256',required=True)
    parser.add_argument('--preparation',choices=['published','zero'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    opts = parser.parse_args()
    write(opts.output,run(opts.sbml,opts.sha256,opts.preparation))
