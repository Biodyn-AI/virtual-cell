"""Freeze full-cell matched-control and own-baseline forecasts for 90 native RNAs."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from fit_flat_rna_promoters import STRENGTH, development_targets
from fit_flat_rna_transient import ARM as TRANSIENT_ARM
from fit_erk_rna_response import solve
from forecast_combined_cell_cycle import combined_model
from native_rna_coverage import RESULTS, read, write
from predict_egf_glycolysis import scaled
from vhcell.flat_rna_promoters import PANEL_SHA, PARENT_SHA, apply_flat_promoters
from vhcell.preincubation import add_ligand_bolus, preincubate
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

ARMS = ['mixed_cycle_parent', *STRENGTH]
# Withdrawal hours, bolus nM, observation minutes and paired PBS availability.
PROTOCOLS = {
    'GSE254479': (48,3.12,[0,540,720,900],False),
    'GSE24391': (48,3.12,[0,20,40,60,120,240,480],False),
    'GSE152409': (18,1.56,[0,1440,2880],True),
    'GSE53405': (18,1.56,[0,20,40,60,120,240],False),
    'GSE69822': (18,1.56,[0,15,40,90,180,300],False),
    'GSE6784': (24,3.12,[0,20,40,60,120,240,480],False),
}


def assay_folds(egf, pbs, all_minutes, minutes):
    indices = [all_minutes.index(t) for t in minutes]
    measured = egf[:,indices]
    denominator = egf[:,:1] if pbs is None else pbs[:,indices]
    if min(measured.min(), denominator.min()) <= 1e-14:
        raise ValueError('Undefined simulated RNA concentration ratio')
    folds = measured/denominator
    if not np.isfinite(folds).all() or not np.all(folds[:,0] == 1.):
        raise ValueError('Invalid simulated RNA folds')
    return folds


def assay_forecasts(arm):
    genes = list(development_targets())
    sbml, _ = combined_model()
    fit_digest = None
    expected = PARENT_SHA
    if arm != 'mixed_cycle_parent':
        fit_path = RESULTS/(arm+'_fit.json.gz')
        fit = read(fit_path)
        fit_digest = sha256(fit_path.read_bytes()).hexdigest()
        sbml = apply_flat_promoters(sbml, fit['gains'], transient=fit.get('transient_gains'))
        expected = fit['sbml_sha256']
    sha = sha256(sbml.encode()).hexdigest()
    if sha != expected:
        raise ValueError('Failed exact reconstruction of fitted model')
    rhs = ConcentrationRHS(sbml, dict.fromkeys(LIGANDS,0.))
    rna_indices = [rhs.species.index('m_'+g) for g in genes]
    forecasts = {}
    protocols = sorted({(p,d) for p,d,_,_ in PROTOCOLS.values()})
    previous = {}
    for grade, rtol in [('standard',1e-9),('tight',1e-11)]:
        preparation = preincubate(rhs,48*3600,rtol=rtol,atol=1e-14,sample_seconds=(18*3600,24*3600))
        for index, (hours,dose) in enumerate(protocols):
            initial = preparation.y[:,index+1]
            if preparation.t[index+1] != hours*3600:
                raise ValueError('Preparation clock mismatch')
            cohorts = [s for s,v in PROTOCOLS.items() if v[:2] == (hours,dose)]
            grid = sorted(set(t for s in cohorts for t in PROTOCOLS[s][2]))
            matrices = {'preparation':initial,
                        'EGF':solve(rhs,add_ligand_bolus(rhs.species,initial,'E',dose),grid,rtol).y}
            if any(PROTOCOLS[s][3] for s in cohorts):
                matrices['PBS'] = solve(rhs,initial,grid,rtol).y
            if grade == 'standard':
                previous[hours] = matrices
                continue
            errors = {key:scaled(np, previous[hours][key], v, 1e-9) for key,v in matrices.items()}
            if max(errors.values()) > 1:
                raise ValueError(f'Unconverged {arm} {hours} hour preparation: {errors}')
            for series in cohorts:
                minutes, paired = PROTOCOLS[series][2:]
                folds = assay_folds(matrices['EGF'][rna_indices], matrices['PBS'][rna_indices] if paired else None,
                                    grid, minutes)
                forecasts[series] = dict(all_state_precision=errors, genes={
                    gene:{'rna_fold':row.tolist()} for gene,row in zip(genes,folds)})
            print(arm, hours, grade, errors, flush=True)
    return dict(arm=arm, sbml_sha256=sha, fit_sha256=fit_digest, panel_sha256=PANEL_SHA,
                full_state_count=len(rhs.species), forecasts=forecasts)


def seal(work):
    arms = {a:read(work/(a+'.json.gz')) for a in ARMS}
    genes = set(development_targets())
    for arm, report in arms.items():
        if report['arm'] != arm or report['panel_sha256'] != PANEL_SHA or set(report['forecasts']) != set(PROTOCOLS):
            raise ValueError('Incomplete sealed forecast arm '+arm)
        if any(set(v['genes']) != genes for v in report['forecasts'].values()):
            raise ValueError('Incomplete registered RNA panel for '+arm)
    for series, (hours,dose,minutes,paired) in PROTOCOLS.items():
        forecast = dict(series=series, rna_minutes=minutes, deprivation_hours=hours, bolus_nM=dose,
                        reference='time-matched PBS' if paired else 'own T0', panel_sha256=PANEL_SHA,
                        quarantined={'CDH1':'Native cell-cycle FZR1 and measured cadherin RNA differ'},
                        sbml_sha256={a:r['sbml_sha256'] for a,r in arms.items()},
                        fit_sha256={a:r['fit_sha256'] for a,r in arms.items()},
                        all_state_precision={a:r['forecasts'][series]['all_state_precision'] for a,r in arms.items()},
                        models={a:r['forecasts'][series]['genes'] for a,r in arms.items()})
        write(RESULTS/('flat90_'+series.lower()+'_forecast.json.gz'), forecast)


def publish_refinement(record, directory):
    if record['arm'] != TRANSIENT_ARM or record['forecasts'].keys() != PROTOCOLS.keys():
        raise ValueError('Incomplete transient refinement')
    for series,(hours,dose,minutes,paired) in PROTOCOLS.items():
        curve = record['forecasts'][series]
        report = dict(series=series,rna_minutes=minutes,deprivation_hours=hours,bolus_nM=dose,
                      reference='time-matched PBS' if paired else 'own T0',panel_sha256=record['panel_sha256'],
                      sbml_sha256=record['sbml_sha256'],fit_sha256=record['fit_sha256'],
                      all_state_precision=curve['all_state_precision'],models={TRANSIENT_ARM:curve['genes']})
        write(directory/('flat90_'+series.lower()+'_refinement.json.gz'),report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=[*ARMS, TRANSIENT_ARM, 'seal'])
    p.add_argument('--work',type=Path,required=True)
    args = p.parse_args()
    if args.operation == 'seal':
        seal(args.work)
    elif args.operation == TRANSIENT_ARM:
        publish_refinement(assay_forecasts(TRANSIENT_ARM), RESULTS)
    else:
        write(args.work/(args.operation+'.json.gz'), assay_forecasts(args.operation))
