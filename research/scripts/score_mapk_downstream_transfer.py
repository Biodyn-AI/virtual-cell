"""Test the frozen MAPK speed against ERK deactivation and RNA in two separate preparations."""
import argparse
from math import isfinite
from pathlib import Path

from score_flat90_transfer import RESULTS, read_json, require, save, sha

SERIES = {'Kiselev': ('flat90_gse69822_score.json.gz',18,1.56,[0,15,40,90,180,300]),
          'Carrera': ('flat90_gupta_stock_score.json.gz',48,3.12,[0,30,90,180])}


def read_transcript_panel(source, name):
    require(name in SERIES, 'Unknown transcript reference')
    panel = {}
    for gene, row in source['genes'].items():
        if name == 'Carrera' and not row['eligible']:
            continue
        values = row['observed_log2'] if name == 'Kiselev' else row['observed']['guide_balanced']
        if all(v is not None and isfinite(v) for v in values):
            require(values[0] == 0., 'Changed own-baseline contrast')
            panel[gene] = values[1:]
    return panel


def evaluate(grade):
    import libsbml
    import numpy as np
    from audit_egfr_ras_input_flux import annotate
    from fit_erk_rna_response import background, solve
    from forecast_acute_egfr_erk import half_crossing, response_scale
    from forecast_mapk_acute_clock import cycle_rates, reset_cycle
    from review_kleiman_increment_transfer import BLUE, RED, increments
    from score_acute_egfr_erk import score_curve
    from score_class_i_a66_rna import summarize
    from simulate_egfr_kinase_block import adjusted_rates, audited_constants
    from vhcell.preincubation import add_ligand_bolus
    from vhcell.rna_regulation_profiles import build_research_profile
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS

    seal = RESULTS / 'mapk_acute_clock_seal.json'
    fit = RESULTS / 'mapk_acute_clock_tight.json.gz'
    require(read_json(seal)['forecasts'][fit.name] == sha(fit), 'Unverified kinetic factor')
    factor = read_json(fit)['fitted_factor']
    xml, _ = build_research_profile(background(), 'flat90-pol2', RESULTS)
    document = libsbml.readSBMLFromString(xml)
    model = document.getModel()
    rhs = ConcentrationRHS(xml, {s:0. for s in LIGANDS})
    weights, _, _ = annotate(model,rhs)
    cycle = cycle_rates(model)
    kinases, _, _ = audited_constants(model)
    blue, red = read_json(BLUE), read_json(RED)
    previous = RESULTS / 'acute_egfr_erk_increment_score.json.gz'
    runs = {}
    tol = {'standard': 1e-8,'tight': 1e-9}[grade]
    for arm, speed in [('native',1.),('candidate',factor)]:
        reset_cycle(rhs.roadrunner, cycle, speed)
        for key,value in adjusted_rates(kinases,list(kinases),1.).items():
            rhs.roadrunner[key] = value
        rna = {}
        for name,(file,hours,dose,minutes) in SERIES.items():
            observed = read_transcript_panel(read_json(RESULTS/file),name)
            prepared = solve(rhs,rhs.initial_state,[0,60*hours],tol).y[:,-1]
            start = add_ligand_bolus(rhs.species,prepared,'E',dose)
            states = solve(rhs,start,minutes,tol).y
            predictions = {}
            for gene in observed:
                values = states[rhs.species.index('m_'+gene)]
                require(values.min()>0., 'Nonpositive RNA readout')
                predictions[gene] = np.log2(values[1:]/values[0]).tolist()
            rna[name] = dict(predicted_log2=predictions,scores=summarize(observed,predictions))
        # Follow Kleiman's full growth, deprivation, saturating EGF and minute-ten inhibitor sequence.
        grown = rhs.initial_state.copy()
        for ligand, value in [('E',3.12),('INS',1722.)]:
            grown[rhs.species.index(ligand)] = value
        grown = solve(rhs,grown,[0,1440],tol).y[:,-1].copy()
        for s in LIGANDS:
            grown[rhs.species.index(s)] = 0.
        deprived = solve(rhs,grown,[0,1440],tol).y[:,-1]
        pulse = add_ligand_bolus(rhs.species,deprived,'E',15.6)
        active = solve(rhs,pulse,[0,10],tol).y[:,-1]
        for k,v in adjusted_rates(kinases,list(kinases),0.).items():
            rhs.roadrunner[k] = v
        seconds = np.arange(3061)
        states = solve(rhs,active,seconds/60,tol).y
        markers = {}
        for marker,channel in [('ppERK','ERK_pT202_Y204'),('pEGFR','EGFR_pY1173')]:
            baseline = float(weights[marker]@deprived)
            curve = weights[marker]@states
            observed = red['assays'][channel]['primary']
            shared = blue['assays'][channel]
            modeled = score_curve(seconds,curve,baseline,observed)['pre_EGF_subtracted']
            markers[marker] = increments(shared['primary'],shared['shared_intervention_index'],observed,modeled)
            markers[marker]['half_seconds'] = half_crossing(seconds,response_scale(curve,baseline))
        runs[arm] = dict(RNA=rna,Kleiman=markers)
    return dict(grade=grade, factor=factor, experiments=runs,source_sha256={p.name:sha(p) for p in
                [fit,seal,BLUE,RED,previous,*[RESULTS/v[0] for v in SERIES.values()],Path(__file__)]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grade',choices=['standard','tight'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    save(args.output,evaluate(args.grade))
