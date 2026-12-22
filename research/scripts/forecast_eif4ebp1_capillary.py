"""Forecast EIF4EBP1 redistribution in the NanoPro and Ben-Hur MCF10A assays."""
import argparse
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from fit_erk_rna_response import ROOT, solve
from native_rna_coverage import write
from predict_egf_glycolysis import scaled
from vhcell.ieg_protein import read_observables, protein_observers, protein_trace
from vhcell.preincubation import add_ligand_bolus, preincubate
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS


def abundances(states,pools,phosphorylated_index):
    # Use the same compartment volumes and copy weights for the phospho and total amounts.
    total = np.asarray(protein_trace(states,pools)['EIF4EBP1']['nmol'])
    weights = [weight for index,weight in pools['EIF4EBP1'] if index==phosphorylated_index]
    if len(weights)!=1 or min(total)<=0:
        raise ValueError('No unique phosphorylated member or positive total pool')
    amount = weights[0]*states[phosphorylated_index]
    fraction = amount/total
    if not np.isfinite(fraction).all() or min(fraction)<0 or max(fraction)>1:
        raise ValueError('Invalid phosphorylated fraction')
    return dict(total_nmol=total.tolist(),phosphorylated_nmol=amount.tolist(),phosphorylated_fraction=fraction.tolist())


PROTOCOLS = {'NanoPro_figure28':(20,93.6,15.),'BenHur_figure3D':(24,7.80,240.)}


def run(source,expected,protocol):
    model = source.read_text()
    if sha256(model.encode()).hexdigest()!=expected:
        raise ValueError('Model differs from its freeze')
    xml = ET.fromstring(model)
    volumes = {s.get('id'):float(s.get('size')) for s in xml.iterfind('.//{*}compartment')}
    locations = {s.get('id'):s.get('compartment') for s in xml.iterfind('.//{*}species')}
    table = read_observables(ROOT/'data/sparced/input_files/Observables.txt')
    rhs = ConcentrationRHS(model,dict.fromkeys(LIGANDS,0.))
    pools = protein_observers(table,'EIF4EBP1',rhs.species,locations,volumes)
    index = rhs.species.index('pEIF4EBP1')
    withdrawal_h,dose_nM,endpoint = PROTOCOLS[protocol]
    minutes = [0.,endpoint]
    for rtol in (1e-9,1e-11):
        prepared = preincubate(rhs,withdrawal_h*3600,rtol=rtol,atol=1e-14).y[:,-1]
        states = {'prepared':prepared}
        for arm,dose in (('EGF',dose_nM),('untreated',0.)):
            bolus = add_ligand_bolus(rhs.species,prepared,'E',dose)
            states[arm] = solve(rhs,bolus,minutes,rtol).y
        if rtol==1e-9:
            standard = states
        else:
            precision = {arm:scaled(np,standard[arm],y,1e-9) for arm,y in states.items()}
            if max(precision.values())>1:
                raise ValueError('Full-cell replay failed '+str(precision))
    profiles = {arm:abundances(states[arm],pools,index) for arm in ('EGF','untreated')}
    contrasts = {}
    for name,reference in (('own_T0',0),('matched_untreated',1)):
        contrasts[name] = {key:series[1]/profiles['untreated'][key][reference]
                           for key,series in profiles['EGF'].items()}
    return dict(sbml_sha256=expected,protocol=protocol,withdrawal_h=withdrawal_h,dose_nM=dose_nM,minutes=minutes,states=len(rhs.species),
                members=[rhs.species[i] for i,_ in pools['EIF4EBP1']],all_state_precision=precision,
                quantities=profiles,EGF_reference_fold=contrasts)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sbml',type=Path,required=True)
    parser.add_argument('--sha256',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--protocol',choices=PROTOCOLS,required=True)
    opts = parser.parse_args()
    write(opts.output,run(opts.sbml,opts.sha256,opts.protocol))
