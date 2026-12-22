"""Test a whole-cell binding-protection scenario for EIF4EBP1 and its translation partner."""
import argparse
from hashlib import sha256
import gzip
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.integrate import solve_ivp

from fit_erk_rna_response import ROOT, background
import predict_egf_glycolysis as energy
from run_ieg_translation_demand import audit_laws
from simulate_ieg_translation_metabolism import EXTRA_REACTIONS
from vhcell.bound_eif4ebp1 import calibration, apply_protection
from vhcell.ieg_protein import read_observables, protein_observers, protein_trace
from vhcell.preincubation import preincubate, add_ligand_bolus
from vhcell.protein_renewal import source_birth, load_reference_rates
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS, BoundedSparseJacobian


def responses(model,table):
    rhs=ConcentrationRHS(model,dict.fromkeys(LIGANDS,0.))
    jac=BoundedSparseJacobian(rhs)
    xml=ET.fromstring(model)
    volumes={e.get('id'):float(e.get('size')) for e in xml.iterfind('.//{*}compartment')}
    loc={e.get('id'):e.get('compartment') for e in xml.iterfind('.//{*}species')}
    pools=protein_observers(table,'MYC,ATR,GRB2,EIF4EBP1',rhs.species,loc,volumes)
    rnai=[i for i,n in enumerate(rhs.species) if n.startswith('m_')]
    laws=audit_laws(model,{'MYC':('vTL100','k102','cMyc'),'EIF4EBP1':EXTRA_REACTIONS['EIF4EBP1']})
    minutes=np.array([0.,15.,60.,120.,300.,540.,1440.])
    arms={}
    standard={}
    for grade,rtol in [('standard',1e-9),('tight',1e-11)]:
        prepared=preincubate(rhs,1080*60,rtol=rtol,atol=1e-14).y[:,-1]
        for arm,dose in [('EGF',1.56),('vehicle',0.)]:
            start=add_ligand_bolus(rhs.species,prepared,'E',dose)
            sol=solve_ivp(rhs,(0.,minutes[-1]*60),start,method='BDF',jac=jac,t_eval=minutes*60,rtol=rtol,atol=1e-14)
            if not sol.success or sol.t[-1]!=minutes[-1]*60:
                raise ValueError('Incomplete whole-cell protein protection run')
            if grade=='standard':
                standard[arm]=sol.y
                continue
            error=energy.scaled(np,standard[arm],sol.y,1e-9)
            if not np.isfinite(error) or error>1:
                raise ValueError('Whole-cell protection simulation failed tolerance tightening')
            arms[arm]=dict(total_protein=protein_trace(sol.y,pools),max_scaled_all_state_error=error,
                markers_nM={n:sol.y[rhs.species.index(n)].tolist() for n in ('EIF4E','EIF4EBP1_EIF4E','ppERKnuc','pRSKnuc')},
                births_nmol_per_second=[source_birth(state,rhs.species,laws) for state in sol.y.T],
                RNA_24h_nM={rhs.species[i][2:]:float(sol.y[i,-1]) for i in rnai})
    return arms


def common_rna_folds(cases,observed):
    # Disallow ratios of solver noise at nominally zero concentrations. All comparisons use the same genes.
    models={}
    for name,arms in cases.items():
        treated,vehicle=(arms[a]['RNA_24h_nM'] for a in ('EGF','vehicle'))
        models[name]={g:float(np.log2(v/vehicle[g])) for g,v in treated.items() if min(v,vehicle[g])>1e-12}
    genes=sorted(set.intersection(*(set(m) for m in models.values())) & {g for g,v in observed.items() if v is not None})
    if not genes:
        raise ValueError('No commonly measurable RNAs')
    errors={n:float(np.mean([abs(values[g]-observed[g]) for g in genes]))
            for n,values in {**models,'constant':dict.fromkeys(genes,0.)}.items()}
    return dict(genes=genes,mean_absolute_log2_error=errors,minimum_evaluable_nM=1e-12)


def paired_rna_assays(cases):
    with gzip.open(ROOT/'results/native_rna_141_score.json.gz') as stream:
        mclean={g:r.get('observed_log2') for g,r in json.load(stream)['genes'].items()}
    with gzip.open(ROOT/'results/flat90_gse152409_score.json.gz') as stream:
        gross={g:r['observed_log2'][1] for g,r in json.load(stream)['genes'].items() if r.get('observed_log2')}
    with gzip.open(ROOT/'results/flat90_shrunk_fit.json.gz') as stream:
        fit=json.load(stream)
        eligible=set(fit['gains'])-set(fit['quarantined'])
    return {'McLean_all_measurable':common_rna_folds(cases,mclean),
            'McLean_resolved_panel':common_rna_folds(cases,{g:v for g,v in mclean.items() if g in eligible}),
            'Gross_resolved_panel':common_rna_folds(cases,{g:v for g,v in gross.items() if g in eligible})}


def audit(out,export):
    parent,identity=build_research_profile(background(),'flat90',ROOT/'results')
    table=read_observables(ROOT/'data/sparced/input_files/Observables.txt')
    rates,measurement=load_reference_rates(ROOT/'results/protein_renewal_reference.json')
    half=next(t/3600 for g,b,t in rates if g=='EIF4EBP1' and b=='basal')
    native=ConcentrationRHS(parent,dict.fromkeys(LIGANDS,0.))
    originals,scales=calibration(native,parent,table,half)
    modified=apply_protection(parent,scales)
    if export:
        with export.open('x') as stream:
            stream.write(modified)
    adjusted=ConcentrationRHS(modified,dict.fromkeys(LIGANDS,0.))
    if adjusted.species!=native.species or not np.array_equal(adjusted.initial_state,native.initial_state):
        raise ValueError('Modified model starting coordinates changed')
    # Reusing the same inventory also tests that basal total loss reached the declared target.
    updated,_=calibration(adjusted,modified,table,half)
    for g in originals:
        def net(inv):
            return sum(inv[g]['source_reactions'].values())-sum(inv[g]['sink_reactions'].values())
        loss=sum(originals[g]['sink_reactions'].values())
        if abs(net(updated)-net(originals))>1e-12*loss:
            raise ValueError('Changed native starting net amount flux for '+g)
    if not np.isclose(updated['EIF4EBP1']['basal_loss_half_hours'],half,rtol=1e-12):
        raise ValueError('Targeted basal loss differs from the source estimate')
    cases={n:responses(model,table) for n,model in [('parent',parent),('protected_complex',modified)]}
    comparison=paired_rna_assays(cases)
    folds={}
    for n,arms in cases.items():
        e,p=arms['EGF'],arms['vehicle']
        folds[n]=dict(protein={g:(np.array(v['nmol'])/p['total_protein'][g]['nmol']).tolist() for g,v in e['total_protein'].items()},
                      measures={g:(np.array(v)/p['markers_nM'][g]).tolist() for g,v in e['markers_nM'].items()
                                if min(p['markers_nM'][g])>0},
                      MYC_birth_ratio=[a['MYC']/b['MYC'] for a,b in zip(e['births_nmol_per_second'],p['births_nmol_per_second'])],
                      RNA_24h_mean_absolute_log2_error=comparison['McLean_all_measurable']['mean_absolute_log2_error'][n],
                      RNA_24h_measured=len(comparison['McLean_all_measurable']['genes']))
    proof=dict(parent_sha256=identity['sbml_sha256'],variant_sha256=sha256(modified.encode()).hexdigest(),
               residence_source_sha256=measurement,scales=scales,shared_sink_fraction=originals['EIF4EBP1']['sink_reactions']['vPd83']/
               sum(originals['EIF4EBP1']['sink_reactions'].values()),basal_inventory=originals,modified_inventory=updated,
               minutes=[0,15,60,120,300,540,1440],deprivation_minutes=1080,cases=cases,EGF_over_vehicle=folds,RNA_24h= comparison)
    with out.open('x') as stream:
        json.dump(proof,stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--export-sbml',type=Path)
    opts=parser.parse_args()
    audit(opts.output,opts.export_sbml)
