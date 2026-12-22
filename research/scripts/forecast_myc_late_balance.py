"""Decompose the selected MCF10A model's matched EGF/PBS MYC protein response."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from scipy.integrate import quad

HOURS = (1, 4, 8, 24, 48)


def protein_from_births(initial_copies, birth_per_second, seconds, loss_per_second):
    """Independently integrate the exact survival-weighted production balance."""
    if seconds < 0 or loss_per_second <= 0 or initial_copies < 0:
        raise ValueError('Invalid protein balance')
    initial = initial_copies * math.exp(-loss_per_second * seconds)
    # Transform to backward elapsed half-life units. Separate long, negligible
    # tails so the quadrature resolves the minutes most relevant to a 48 h stock.
    upper = loss_per_second*seconds
    edges = sorted({0., upper, *[x for x in (1., 4., 16., 48., 128.) if x < upper]})
    return initial + sum(quad(lambda u: math.exp(-u)*birth_per_second(seconds-u/loss_per_second)/loss_per_second,
                              a, b, epsrel=2e-8, epsabs=1e-6)[0] for a,b in zip(edges, edges[1:]))


def fold_decomposition(treated, vehicle):
    def ratio(field):
        return treated[field]/vehicle[field]
    birth, stock = ratio('birth_copies_per_s'), ratio('protein_copies')
    loss = ratio('loss_per_s')
    if not math.isclose(birth, ratio('rna_nM')*ratio('eif4e_saturation'), rel_tol=1e-10):
        raise ValueError('Translation law does not factor into RNA and EIF4E usage')
    return dict(RNA_fold=ratio('rna_nM'), EIF4E_saturation_fold=ratio('eif4e_saturation'),
                birth_fold=birth, clearance_rate_fold=loss, dynamic_lag_fold=stock*loss/birth,
                protein_fold=stock)


def forecast():
    import numpy as np
    from simulate_myc_protein_kinetics import ROOT, MODEL_DIGESTS, AVOGADRO, NUCLEUS_L, CYTOPLASM_L, integrate, make_rhs, selected_model
    from vhcell.preincubation import add_ligand_bolus, preincubate

    _, rhs = make_rhs(selected_model(), 'current')
    names = rhs.species
    rr = rhs.roadrunner
    protein_index, rna_index, factor_index = (names.index(n) for n in ('cMyc','m_MYC','EIF4E'))
    birth_k, half_saturation, loss = rr['k102_1'], rr['k102_2'], rr['k226']*CYTOPLASM_L/NUCLEUS_L
    copy_scale = CYTOPLASM_L*1e-9*AVOGADRO
    grid = np.asarray([0,*HOURS],dtype=float)*60.
    reference = ROOT/'results/gross_myc_protein_kinetics_forecast.json'
    reference_body = reference.read_bytes()
    anchor = json.loads(reference_body)['models']['current']['egf_over_pbs_fold']
    errors = []
    for rtol in (1e-7,1e-9):
        prep = preincubate(rhs,18*3600.,rtol=rtol,atol=1e-12).y[:,-1]
        arms = {}
        for arm,dose in [('PBS',0.),('EGF',1.56)]:
            initial = add_ligand_bolus(names,prep,'E',dose)
            solution = integrate(rhs,initial,grid,rtol)
            def birth(t):
                state = solution.sol(t)
                free = state[factor_index]
                return birth_k*state[rna_index]*free/(half_saturation+free)*copy_scale
            rows = []
            for hour in (0,*HOURS):
                t = hour*3600.
                state = solution.sol(t)
                rhs(t,state)
                copies = state[protein_index]*NUCLEUS_L*1e-9*AVOGADRO
                birth_rate = birth(t)
                reconstructed = protein_from_births(initial[protein_index]*NUCLEUS_L*1e-9*AVOGADRO,birth,t,loss)
                if not math.isclose(birth_rate,rr['vTL100']*1e-9*AVOGADRO,rel_tol=1e-11):
                    raise ValueError('Analytic/live translation rate mismatch')
                if not math.isclose(copies*loss,rr['vTLCd83']*1e-9*AVOGADRO,rel_tol=1e-11):
                    raise ValueError('Analytic/live loss rate mismatch')
                errors.append(abs(reconstructed/copies-1))
                rows.append(dict(hour=hour, rna_nM=float(state[rna_index]),eif4e_free_nM=float(state[factor_index]),
                    eif4e_saturation=float(state[factor_index]/(half_saturation+state[factor_index])),
                    nuclear_beta_catenin_nM=float(state[names.index('bCATENINnuc')]),
                    rna_birth_copies_per_s=float(rr['vTC100']*1e-9*AVOGADRO),
                    rna_loss_copies_per_s=float(rr['vTCd100']*1e-9*AVOGADRO),
                    birth_copies_per_s=float(birth_rate),loss_copies_per_s=float(copies*loss),
                    loss_per_s=float(loss),protein_copies=float(copies),reconstructed_copies=float(reconstructed)))
            arms[arm] = rows
        ratios = [fold_decomposition(e,p) for e,p in zip(arms['EGF'][1:], arms['PBS'][1:])]
        if rtol==1e-7:
            standard = ratios
    precision = max(abs(math.log2(s[k]/t[k])) for s,t in zip(standard,ratios) for k in s)
    if precision>.001 or max(errors)>1e-5 or not np.allclose([v['protein_fold'] for v in ratios],anchor,rtol=1e-9):
        raise ValueError('Precision, balance or prior-protein-replay check failed')
    return dict(hours=list(HOURS),arms_with_time_zero=arms,matched=ratios,
                max_standard_tight_abs_log2=precision,max_reconstruction_relative_error=max(errors),
                selected_sbml_sha256=MODEL_DIGESTS['current'],prior_forecast_sha256=sha256(reference_body).hexdigest(),
                protein_half_life_minutes=math.log(2)/loss/60,source_second=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    path=parser.parse_args().out
    output=forecast()
    with path.open('x') as stream:
        json.dump(output,stream,allow_nan=False,separators=(',',':'))
        stream.write('\n')
