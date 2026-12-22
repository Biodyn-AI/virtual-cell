"""Forecast the locked pooled-promoter settings on three EGF protocols without assay data."""
import argparse
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp

from fit_broad_rna_promoters import FIT, ROOT, selected_sbml
from predict_egf_glycolysis import scaled
from vhcell.broad_rna_promoters import build_broad_rna_sbml, PANEL
from vhcell.preincubation import preincubate, add_ligand_bolus
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import BoundedSparseJacobian, ConcentrationRHS

ARMS = ('selected','pooled_promoters','foxo_only','attenuation_only')
# Separate culture preparations and different denominators are assay properties.
CASES = {'gse6784': (24,3.12,[0,20,40,60,120,240,480]),
         'gse254479': (48,3.12,[0,540,720,900]),
         '24h_egf': (18,1.56,[0,1440]), '24h_vehicle': (18,0.,[0,1440])}


def output_path(folder, label):
    return folder / f'broad_rna_promoter_{label}.json.gz'


def write(path, report):
    payload = (json.dumps(report,separators=(',',':'),allow_nan=False)+'\n').encode()
    with path.open('xb') as stream:
        stream.write(gzip.compress(payload,mtime=0))


EXTRA_CASES = {'gse53405': (18,1.56,[0,20,40,60,120,240]),
               'gse24391': (48,3.12,[0,20,40,60,120,240,480])}


def forecast(name, cases=CASES):
    fit = json.loads(FIT.read_bytes())
    parameters = fit['parameters']
    odds = parameters['foxo_odds'] if name in ('pooled_promoters','foxo_only') else 1.
    attenuation = parameters['inducible_fraction'] if name in ('pooled_promoters','attenuation_only') else 1.
    parent = selected_sbml()
    metadata = dict(foxo_odds=odds,inducible_fraction=attenuation)
    if name=='erk_gene_gain':
        from vhcell.erk_rna_response import apply_erk_rna_response
        body = (ROOT/'results/erk_broad_rna_fit.json').read_bytes()
        fit_sha = sha256(body).hexdigest()
        if fit_sha!='97a4ae64fc0af34bc2c6cbae4f637599627602a5a79bb356265f3335f6ef7037':
            raise ValueError('ERK gain calibration digest mismatch')
        variant = apply_erk_rna_response(parent,json.loads(body)['gains'])
        metadata = {'erk_gain_fit_sha256':fit_sha}
    else:
        variant, _ = build_broad_rna_sbml(parent,odds,attenuation)
    digest = sha256(variant.encode()).hexdigest()
    if ((name=='selected' and digest != fit['selected_sbml_sha256'])
            or (name=='pooled_promoters' and digest != fit['candidate_sbml_sha256'])):
        raise ValueError('Locked model digest mismatch')
    rhs = ConcentrationRHS(variant,{ligand:0. for ligand in LIGANDS})
    indices = [rhs.species.index('m_'+g) for g in PANEL]
    prior = {}
    report = dict(arm=name, fit_sha256=sha256(FIT.read_bytes()).hexdigest(), sbml_sha256=digest,
                  parameters=metadata, floating_states=len(rhs.species),
                  nM={},all_state_scaled_errors={},RNA_species=list(PANEL))
    preparation_seconds = sorted({hours*3600 for hours,_,_ in cases.values()})
    for rtol in (1e-9,1e-11):
        prep = preincubate(rhs,preparation_seconds[-1],rtol=rtol,atol=1e-14,sample_seconds=preparation_seconds[:-1])
        states = {'preparation':prep.y}
        for case, (hours,dose,minutes) in cases.items():
            initial = add_ligand_bolus(rhs.species,prep.y[:,list(prep.t).index(hours*3600)],'E',dose)
            times = np.asarray(minutes)*60.
            solution = solve_ivp(rhs,(0.,times[-1]),initial,method='BDF',t_eval=times,
                                 jac=BoundedSparseJacobian(rhs),rtol=rtol,atol=1e-14)
            if not solution.success or not np.array_equal(solution.t,times) or not np.isfinite(solution.y).all():
                raise ValueError('Failed cohort solve '+case+': '+solution.message)
            states[case] = solution.y
        if prior:
            for case, values in states.items():
                discrepancy = scaled(np,prior[case],values,1e-9)
                if discrepancy>1:
                    raise ValueError(f'Convergence failed for {name}, {case}: {discrepancy}')
                report['all_state_scaled_errors'][case] = discrepancy
                if case!='preparation':
                    rna = values[indices]
                    if rna.min() <= 0:
                        raise ValueError('Undefined positive-baseline RNA: '+case)
                    report['nM'][case] = rna.tolist()
        prior = states
        print(name, rtol, 'finished',file=sys.stderr,flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm',choices=[*ARMS,'erk_gene_gain','assemble'])
    parser.add_argument('--directory',type=Path,default=ROOT/'results')
    parser.add_argument('--extra-cohorts',action='store_true',help='Use the subsequent two culture protocols and all five locked models')
    args=parser.parse_args()
    arms = (*ARMS,'erk_gene_gain') if args.extra_cohorts else ARMS
    cases = EXTRA_CASES if args.extra_cohorts else CASES
    if args.arm != 'assemble' and args.arm not in arms:
        parser.error('ERK challenger is included in --extra-cohorts')
    prefix = 'extra_' if args.extra_cohorts else ''
    if args.arm!='assemble':
        write(output_path(args.directory,prefix+args.arm),forecast(args.arm,cases))
        return
    parts = {arm:json.loads(gzip.decompress(output_path(args.directory,prefix+arm).read_bytes())) for arm in arms}
    for case in cases:
        if case=='24h_vehicle':
            continue
        report = dict(rna_minutes=cases[case][2],models={},arm_sha256={})
        report['normalization'] = 'same-time EGF/vehicle' if case=='24h_egf' else 'own-T0'
        for arm, part in parts.items():
            if part['arm']!=arm or part['RNA_species']!=list(PANEL) or part['fit_sha256']!=sha256(FIT.read_bytes()).hexdigest():
                raise ValueError('Incorrect arm or stale fit input')
            rna = np.asarray(part['nM'][case])
            denominator = np.asarray(part['nM']['24h_vehicle']) if case=='24h_egf' else rna[:,0:1]
            folds = rna/denominator
            if not np.isfinite(folds).all() or not np.all(folds[:,0]==1.) or (folds<=0).any():
                raise ValueError('Undefined RNA fold for '+case)
            report['models'][arm] = {gene:dict(rna_fold=folds[i].tolist()) for i,gene in enumerate(PANEL)}
            report['arm_sha256'][arm] = sha256(output_path(args.directory,prefix+arm).read_bytes()).hexdigest()
        write(output_path(args.directory,'forecast_'+case),report)


if __name__=='__main__':
    main()
