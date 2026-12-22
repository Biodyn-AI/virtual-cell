"""Calibrate the two cell-cycle cofactor pools against human FZR1 measurements."""
import argparse
import csv
from hashlib import sha256
import json
from math import isfinite, log, log2
from pathlib import Path

import libsbml
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from audit_myc_protein_turnover import AVOGADRO
from fit_erk_rna_response import ROOT, background
from predict_egf_glycolysis import scaled
from vhcell.preincubation import add_ligand_bolus, preincubate
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import BoundedSparseJacobian, ConcentrationRHS

PLAN = ROOT/'docs/FZR1_PROTEIN_TRANSFER_PROTOCOL.md'
SOURCE = ROOT/'results/fzr1_occupancy_freeze.json'
FORECAST = ROOT/'results/fzr1_protein_scenarios.json'
TIMES = [0,60,1440]


def balanced_partition(total, decay, cyclin, k):
    if not all(isfinite(v) and v>0 for v in (total,decay,*k.values())) or not isfinite(cyclin) or cyclin<0:
        raise ValueError('Invalid protein total, rates or cyclin activities')
    # Fixing total renewal sets a common multiplier for the native active and inactive sinks.
    def loss_scale(i):
        return decay*total/(k['k374']*i+k['k376']*(total-i))

    def net_inactive(i):
        a = total-i
        inactivation = k['k372_1']*cyclin*a/(k['k372_2']+a)
        activation = k['k373_1']*i/(k['k373_2']+i)
        return inactivation-activation-k['k374']*i*loss_scale(i)

    i = brentq(net_inactive,0.,total,xtol=1e-14)
    return dict(active_nM=total-i,inactive_nM=i,loss_scale=loss_scale(i),birth_nM_per_s=total*decay)


def construct(parent, source, fraction):
    if not 0<fraction<=1 or sha256(parent.encode()).hexdigest()!='0166d22b8da8dc9d588922af7fd84aa7f2152d4c06dbabf13f0ee36859697c6f':
        raise ValueError('Require the registered parent and a physical nuclear allocation')
    doc = libsbml.readSBMLFromString(parent)
    model = doc.getModel()
    pools = ('Cdh1a','Cdh1i')
    conc = {s:model.getSpecies(s).getInitialConcentration() for s in (*pools,'Ma','Mb','m_CDH1')}
    k = {p:model.getParameter(p).getValue() for p in ('k372_1','k372_2','k373_1','k373_2','k374','k376')}
    if any(model.getParameter(p).getValue()!=0. for p in ('k164','k375')):
        raise ValueError('Additional Cdh1 clearance or birth is active')
    unit = model.getCompartment('Nucleus').getSize()*1e-9*AVOGADRO
    if any(model.getSpecies(s).getCompartment()!='Nucleus' for s in (*pools,'m_CDH1')):
        raise ValueError('Unexpected compartment')
    native_total = sum(conc[s] for s in pools)
    old_birth = model.getParameter('k23_1').getValue()*conc['m_CDH1']
    target = fraction*source['copies']/unit
    decay = log(2.)/(source['basal_half_hours']*3600.)
    solved = balanced_partition(target,decay,conc['Ma']+conc['Mb'],k)
    for species,field in zip(pools,('active_nM','inactive_nM')):
        if model.getSpecies(species).setInitialConcentration(solved[field])!=libsbml.LIBSBML_OPERATION_SUCCESS:
            raise ValueError('Could not initialize the cofactor')
    parameters = {'k23_1':solved['birth_nM_per_s']/conc['m_CDH1'], **{p:k[p]*solved['loss_scale'] for p in ('k374','k376')}}
    for p,value in parameters.items():
        if model.getParameter(p).setValue(value)!=libsbml.LIBSBML_OPERATION_SUCCESS:
            raise ValueError('Could not calibrate the cofactor')
    old_stock = dict(protein_copies=native_total*unit,rna_copies=conc['m_CDH1']*unit,
                     birth_copies_s=old_birth*unit,replacement_half_hours=log(2.)*native_total/(old_birth*3600.))
    return libsbml.writeSBMLToString(doc),dict(nuclear_fraction=fraction,copies_per_nM=unit,native=old_stock,
                                                calibrated_copies=target*unit,parameters=parameters,partition=solved)


def simulate(xml, calibrated):
    rhs = ConcentrationRHS(xml,dict.fromkeys(LIGANDS,0.))
    jac = BoundedSparseJacobian(rhs)
    names = ['Cdh1a','Cdh1i','cMyc','Skp2','Cb','m_CDH1']
    idx = {n:rhs.species.index(n) for n in names}
    initial_net = rhs(0.,rhs.initial_state)
    if calibrated and max(abs(initial_net[idx[n]]) for n in ('Cdh1a','Cdh1i'))>1e-12:
        raise ValueError('Protein partition does not balance in the executable model')
    output, references = {}, {}
    for grade,rtol in [('standard',1e-9),('tight',1e-11)]:
        prepared = preincubate(rhs,1080*60,rtol=rtol,atol=1e-14).y[:,-1]
        for arm,dose in [('EGF',1.56),('vehicle',0.)]:
            start = add_ligand_bolus(rhs.species,prepared,'E',dose)
            answer = solve_ivp(rhs,(0.,TIMES[-1]*60),start,t_eval=np.asarray(TIMES)*60,method='BDF',
                               rtol=rtol,atol=1e-14,jac=jac)
            if not answer.success or not np.array_equal(answer.t,np.asarray(TIMES)*60) or not np.isfinite(answer.y).all():
                raise ValueError('Incomplete signaling time course')
            if grade=='standard':
                references[arm] = answer.y
                continue
            err = scaled(np,references[arm],answer.y,1e-9)
            if not np.isfinite(err) or err>1:
                raise ValueError('All-state tolerance check failed')
            series = {n:answer.y[i].tolist() for n,i in idx.items()}
            total = answer.y[idx['Cdh1a']]+answer.y[idx['Cdh1i']]
            series['FZR1_nuclear_nM'] = total.tolist()
            series['FZR1_active_fraction'] = (answer.y[idx['Cdh1a']]/total).tolist()
            output[arm] = dict(series=series,max_scaled_all_state_error=err)
    folds = {n:[x/y for x,y in zip(v,output['vehicle']['series'][n],strict=True)]
             for n,v in output['EGF']['series'].items()}
    return dict(minutes=TIMES,state_count=len(rhs.species),arms=output,egf_vehicle_fold=folds)


def freeze(sequences, export):
    protein = json.loads(SOURCE.read_bytes())['ancestry']['human_basal_protein']['FZR1']
    if protein['accession']!='Q9UM11-2' or protein['basal_fit_r2']<.9:
        raise ValueError('Unrecognized human basal assay')
    chains = {}
    for a in ('Q9UM11-2','Q9UM11','NP_057347.2'):
        body = (sequences/(a+'.fasta')).read_bytes()
        header,*seq = body.decode().splitlines()
        if a not in header or 'Homo sapiens' not in header:
            raise ValueError('Unexpected sequence identity')
        chain = ''.join(seq)
        chains[a] = dict(residues=len(chain),sequence_sha256=sha256(chain.encode()).hexdigest(),source_sha256=sha256(body).hexdigest())
    expected = '1f7e5648b5fc255a61f5bd45972cd415e5806cecf33a31fe9cc4c86b8e670463'
    if any(chains[a]['sequence_sha256']!=expected for a in ('Q9UM11-2','NP_057347.2')):
        raise ValueError('Basal pulse accession differs from the MANE Select FZR1 chain')
    parent,_ = build_research_profile(background(),'flat90',ROOT/'results')
    scenarios = {}
    for label,fraction in [('parent',None),('whole_cell_in_nucleus',1.),('half_in_nucleus',.5)]:
        xml,details = (parent,None) if fraction is None else construct(parent,protein,fraction)
        if fraction is not None:
            (export/(label+'.xml')).write_text(xml)
        scenarios[label] = dict(model_sha256=sha256(xml.encode()).hexdigest(),calibration=details,
                                forecast=simulate(xml,fraction is not None))
    return dict(source_sha256=sha256(SOURCE.read_bytes()).hexdigest(),plan_sha256=sha256(PLAN.read_bytes()).hexdigest(),
                code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),sequences=chains,scenarios=scenarios)


def score(ms):
    forecast = json.loads(FORECAST.read_bytes())
    if forecast['plan_sha256']!=sha256(PLAN.read_bytes()).hexdigest() or forecast['code_sha256']!=sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError('Frozen comparison has changed')
    stamp = json.loads((ROOT/'results/myc_mclean_tmt_24h.json').read_bytes())['files']['gene']['sha256']
    if sha256(ms.read_bytes()).hexdigest()!=stamp:
        raise ValueError('Changed McLean gene table')
    with ms.open() as stream:
        rows = [r for r in csv.DictReader(stream,delimiter='\t') if r['Index']=='FZR1']
    eligible = len(rows)==1 and rows[0]['ProteinID'] in ('Q9UM11-2','Q9UM11')
    scored = {}
    if eligible:
        for i,h in enumerate((1,24),1):
            fold = float(rows[0][f'egf_{h}hr'])/float(rows[0][f'pbs_{h}hr'])
            forecasts = {n:s['forecast']['egf_vehicle_fold']['FZR1_nuclear_nM'][i] for n,s in forecast['scenarios'].items()}
            scored[str(h)] = dict(observed=fold,forecasts=forecasts,absolute_log2_error={n:abs(log2(v/fold))
                                  for n,v in {**forecasts,'constant':1.}.items()})
    return dict(eligible=eligible,source_sha256=stamp,forecast_sha256=sha256(FORECAST.read_bytes()).hexdigest(),
                matched_rows=len(rows),reported_protein_accessions=[r['ProteinID'] for r in rows],scores=scored)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='action',required=True)
    f = commands.add_parser('freeze')
    f.add_argument('sequences',type=Path)
    f.add_argument('export',type=Path)
    s = commands.add_parser('score')
    s.add_argument('ms',type=Path)
    args = cli.parse_args()
    record = freeze(args.sequences,args.export) if args.action=='freeze' else score(args.ms)
    out = FORECAST if args.action=='freeze' else ROOT/'results/fzr1_mclean_protein.json'
    with out.open('x') as stream:
        json.dump(record,stream,indent=2,sort_keys=True,allow_nan=False)
        stream.write('\n')
