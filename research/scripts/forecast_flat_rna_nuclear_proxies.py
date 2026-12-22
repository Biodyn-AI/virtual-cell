"""Freeze model RNA birth and mature stock trajectories for the Carrera nuclear EGF time course."""
import argparse
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from fit_erk_rna_response import forecast, solve
from fit_flat_rna_promoters import development_targets
from native_rna_coverage import write
from predict_egf_glycolysis import scaled
from vhcell.preincubation import add_ligand_bolus, preincubate
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

MINUTES = [0,30,90,180]


def own_baseline(values,minutes=MINUTES):
    levels = np.asarray(values,float)
    times = np.asarray(minutes,float)
    if (times.ndim!=1 or len(times)<2 or times[0]!=0 or not np.isfinite(times).all() or not np.all(np.diff(times)>0)
            or levels.ndim!=2 or levels.shape[1]!=len(times) or not np.isfinite(levels).all() or not np.all(levels>0)):
        raise ValueError('RNA stock and birth proxies must have a positive value on every registered sample')
    return levels/levels[:,:1]


def run(source,expected,*,series='E-MTAB-9881',minutes=MINUTES,withdrawal_h=48,dose_nM=3.12):
    sbml = source.read_text()
    if sha256(sbml.encode()).hexdigest()!=expected:
        raise ValueError('Supplied model differs from its freeze')
    xml = ET.fromstring(sbml)
    compartments = {c.get('id'):float(c.get('size')) for c in xml.iterfind('.//{*}compartment')}
    volumes = {s.get('id'):compartments[s.get('compartment')] for s in xml.iterfind('.//{*}species')}
    reactions = {}
    for rxn in xml.iterfind('.//{*}reaction'):
        if rxn.get('id').startswith('vTC'):
            for product in rxn.iterfind('{*}listOfProducts/{*}speciesReference'):
                if product.get('species') in reactions or float(product.get('stoichiometry'))!=1:
                    raise ValueError('Ambiguous native transcription source')
                reactions[product.get('species')] = rxn.get('id')
    genes = sorted(set(development_targets())-{'CDH1'})
    rhs = ConcentrationRHS(sbml,dict.fromkeys(LIGANDS,0.))
    rr = rhs.roadrunner.model
    rxn_ids = list(rr.getReactionIds())
    indices = [rhs.species.index('m_'+g) for g in genes]
    birth_indices = [rxn_ids.index(reactions['m_'+g]) for g in genes]
    rna_volumes = np.array([volumes['m_'+g] for g in genes])
    for rtol in (1e-9,1e-11):
        prep = (preincubate(rhs,withdrawal_h*3600,rtol=rtol,atol=1e-14).y[:,-1]
                if withdrawal_h else rhs.initial_state.copy())
        states = solve(rhs,add_ligand_bolus(rhs.species,prep,'E',dose_nM),minutes,rtol).y
        births = []
        for i,minute in enumerate(minutes):
            rr.setTime(minute*60)
            rr.setFloatingSpeciesConcentrations(states[:,i])
            births.append(np.asarray(rr.getReactionRates())[birth_indices]/rna_volumes)
        mature = own_baseline(states[indices],minutes)
        precursor = own_baseline(np.asarray(births).T,minutes)
        outputs = {'preparation':prep,'full_state':states,'birth_folds':precursor,'mature_folds':mature}
        if rtol==1e-9:
            previous = outputs
        else:
            precision = {k:scaled(np,previous[k],v,1e-9) for k,v in outputs.items()}
            if max(precision.values())>1:
                raise ValueError(series+' failed numerical replay: '+str(precision))
    return dict(series=series,minutes=minutes,withdrawal_h=withdrawal_h,dose_nM=dose_nM,sbml_sha256=expected,
                reference='own T0',all_state_precision=precision,genes={g:{'mature_fold':m.tolist(),
                'synthesis_fold':s.tolist()} for g,m,s in zip(genes,mature,precursor)})


def paired_nuclear(source,expected):
    sbml = source.read_text()
    if sha256(sbml.encode()).hexdigest()!=expected:
        raise ValueError('Supplied model differs from its freeze')
    genes = sorted(set(development_targets())-{'CDH1'})
    registered = forecast(sbml,genes,'E-MTAB-5370',protocol=(48,3.12,[0,30]),paired=True)
    return dict(series='E-MTAB-5370',minutes=[0,30],withdrawal_h=48,dose_nM=3.12,sbml_sha256=expected,
                reference='time-matched vehicle',all_state_precision=registered['all_state_precision'],
                genes={g:{'mature_fold':v['rna_fold']} for g,v in registered['models']['erk_gene_gain'].items()})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sbml',type=Path,required=True)
    p.add_argument('--sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--paired-nuclear',action='store_true')
    p.add_argument('--series',default='E-MTAB-9881')
    p.add_argument('--minutes',nargs='+',type=int,default=MINUTES)
    p.add_argument('--dose-nm',type=float,default=3.12)
    p.add_argument('--withdrawal-h',type=float,default=48)
    args = p.parse_args()
    if args.paired_nuclear:
        if (args.series,args.minutes,args.dose_nm,args.withdrawal_h)!=('E-MTAB-9881',MINUTES,3.12,48):
            p.error('--paired-nuclear runs its fixed E-MTAB-5370 reference protocol')
        record = paired_nuclear(args.sbml,args.sha256)
    else:
        record = run(args.sbml,args.sha256,series=args.series,minutes=args.minutes,
                     withdrawal_h=args.withdrawal_h,dose_nM=args.dose_nm)
    write(args.output,record)
