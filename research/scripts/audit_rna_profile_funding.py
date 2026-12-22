"""Check finite translation in EGF and vehicle CLI output by independent flux quadrature."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from audit_ieg_translation_48h import verify_ntp_source
from fit_erk_rna_response import ROOT, background
import simulate_ieg_translation_metabolism as finite
from vhcell.ieg_translation_demand import integrate_births
from vhcell.protected_4ebp1_profile import SCALES, protected_flat90
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import BoundedSparseJacobian, ConcentrationRHS


def check_chain_balance(stocks, names, births, references, volume):
    """Compare integrated chain flux to the output meters and closed nucleotide balance."""
    meter_error = max(float(np.max(abs(stocks[names.index(g+'_meter'),1:]/chain[1:]-1)))
                      for g,chain in births.items())
    charged, elongated = (sum(births[g]*reference['per_chain'][key]/volume for g,reference in references.items())
                          for key in ('ATP_to_AMP','GTP_to_GDP'))
    ppi = stocks[names.index('PPi_accounting')]
    ntp = stocks[names.index('NTP')]
    ppi_error = float(np.max(abs((ppi[1:]-ppi[0])/charged[1:]-1)))
    ntp_error = float(np.max(abs(ntp-(ntp[0]-elongated))))
    if (not np.isfinite([meter_error,ppi_error,ntp_error]).all() or meter_error>1e-5 or ppi_error>1e-5
            or ntp_error>1e-10 or np.min(ntp)<=0):
        raise ValueError('Independent chains, PPi or NTP balance disagrees with simulator')
    return dict(max_meter_relative_error=meter_error, max_PPi_relative_error=ppi_error, max_NTP_error_M=ntp_error)


def verify_reported_costs(report, births, references):
    """Check the displayed chain counts and every chain-dependent cost against independent integrals."""
    maximum = 0.
    if set(report) != set(births):
        raise ValueError('Incomplete gene-specific translation demand')
    for gene, chains in births.items():
        expected = {'gross_chain_birth_mol': chains,
                    **{key+'_mol': chains*count for key,count in references[gene]['per_chain'].items()}}
        if set(report[gene]) != set(expected):
            raise ValueError('Incomplete gene-specific chain cost units')
        for key, values in expected.items():
            reported = np.asarray(report[gene][key])
            if reported.shape != values.shape or reported[0] != 0 or not np.isfinite(reported).all():
                raise ValueError('Invalid gene-specific cost trajectory')
            error = float(np.max(np.abs(reported[1:]/values[1:]-1)))
            maximum = max(maximum,error)
    if not np.isfinite(maximum) or maximum > 1e-5:
        raise ValueError('Reported gene-specific demand disagrees with independent quadrature')
    return maximum


def basal_effects(parent, protected):
    """Verify the net basal balances using instantiated SBML reaction rates at identical cell stocks."""
    models = [ConcentrationRHS(m, dict.fromkeys(LIGANDS,0.)) for m in (parent,protected)]
    if models[0].species != models[1].species or not np.array_equal(models[0].initial_state,models[1].initial_state):
        raise ValueError('Protection changed native species topology or initial stocks')
    for rhs in models:
        rhs(0., rhs.initial_state)
    rates = {}
    for key,rid in [('complex_loss','vPd83'),('EIF4EBP1_birth','vTL123'),('EIF4E_birth','vTL131')]:
        original,changed = (float(rhs.roadrunner[rid]) for rhs in models)
        if min(original,changed) <= 0 or not np.isclose(changed/original,SCALES[key],rtol=1e-13,atol=0.):
            raise ValueError('Basal reaction extent differs from its registered scale: '+rid)
        rates[key] = dict(reaction=rid,original_nmol_s=original,protected_nmol_s=changed,scale=changed/original)
    saved = rates['complex_loss']['original_nmol_s'] - rates['complex_loss']['protected_nmol_s']
    for gene in ('EIF4EBP1_birth','EIF4E_birth'):
        reduction = rates[gene]['original_nmol_s'] - rates[gene]['protected_nmol_s']
        if not np.isclose(reduction,saved,rtol=1e-13,atol=0.):
            raise ValueError('Shared sink and individual basal birth changes do not balance')
    return rates


def independent_chains(rhs, seconds, laws, rtol):
    source = solve_ivp(rhs,(0.,seconds[-1]),rhs.initial_state.copy(),method='BDF',dense_output=True,
                       jac=BoundedSparseJacobian(rhs),rtol=rtol,atol=1e-14)
    if not source.success or source.t[-1] != seconds[-1]:
        raise ValueError('Independent signaling solve incomplete')
    low, high = (integrate_births(source.sol,rhs.species,laws,seconds,degree) for degree in (4,8))
    error = max(float(np.max(abs(low[g][1:]/high[g][1:]-1))) for g in laws)
    if not np.isfinite(error) or error>1e-7:
        raise ValueError('Flux quadrature failed to converge')
    return source, high, error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    body = args.run.read_bytes()
    run = json.loads(body)
    minutes = np.asarray(run['metabolic_times_minutes'])
    profile = run['rna_regulation']['profile']
    parent = background()
    candidate,identity = build_research_profile(parent,profile,ROOT/'results')
    expected_sha = identity['sbml_sha256']
    protection = run.get('protein_feedback')
    if protection is not None:
        flat90 = candidate
        candidate, registered = protected_flat90(flat90,ROOT/'results')
        if registered != protection or run['rna_regulation'] != identity:
            raise ValueError('Mismatched RNA regulation or protein feedback receipt')
        expected_sha = registered['sbml_sha256']
    ledger,ledger_digest = finite.load_reference_ledger()
    expanded = run['translation_load']['profile'] == 'nine-genes'
    laws,references,_,starts = finite.funding_inputs(candidate,ledger,reference_sbml=parent,expanded=expanded)
    names = [*finite.NAMES[:28], *[g+'_meter' for g in laws]]
    if (sha256((ROOT/finite.energy.RAW).read_bytes()).hexdigest()!=finite.energy.PINS[finite.energy.RAW]
            or run['translation_load']['reference_ledger_sha256']!=ledger_digest
            or run['variant_sha256']!=expected_sha or run['ligand']!='EGF'
            or run['translation_load']['profile'] not in ('three-genes','nine-genes')
            or run['translation_load']['MANE_Select'] != references or run['metabolic_state_names'] != names
            or ((not expanded and minutes[-1]!=2880.) or minutes[-1]>2880.)
            or (expanded and (run['translation_load']['MANE_audit_sha256'] != finite.MANE_AUDIT_SHA
                              or run['translation_load']['translation_reactions'] != laws))
            or [case['dose_nM'] for case in run['cases']]!=[1.56,0.] or 'preparation' in run
            or 'treated_PKM2_capacity_fraction' in run):
        raise ValueError('Unexpected reference chains, model, protocol, or finite translation state order')
    verify_ntp_source(finite.core.nominal_parameters())
    receipt = dict(profile=profile, sbml_sha256=expected_sha, source_run_sha256=sha256(body).hexdigest(),
                   fit_sha256=identity['fit_sha256'], reference_ledger_sha256=ledger_digest,
                   minutes=minutes.tolist(), metabolic_states=len(names), cases={})
    if protection is not None:
        receipt.update(protein_feedback=protection, basal_effects=basal_effects(flat90,candidate))
    for case in run['cases']:
        dose = case['dose_nM']
        rhs = ConcentrationRHS(candidate,{ligand:dose if ligand=='E' else 0. for ligand in LIGANDS})
        seconds = minutes*60.
        independent, high, quad_error = independent_chains(rhs,seconds,laws,1e-11)
        stocks = np.asarray(case['metabolic_states']).T
        if not np.array_equal(stocks[:,0],np.r_[starts['tight'],np.zeros(len(laws)-1)]):
            raise ValueError('Finite model starting stocks differ')
        checks = check_chain_balance(stocks,names,high,references,laws['DUSP6']['source_volume_L'])
        precision = [case['standard_tight_scaled_signal_error'],*case['standard_tight_scaled_metabolic_errors']]
        if not np.isfinite(precision).all() or max(precision)>1:
            raise ValueError('CLI paired signaling, metabolic and chain solve failed to converge')
        diagnostics = case['finite_translation_diagnostics']
        arm = dict(
            **checks, quadrature_max_relative_error=quad_error, paired_scaled_errors=precision,
            audited_times=diagnostics['audited_times'],
            currency_minimum_M=diagnostics['min_currency_M'],
            conservation_max_drift_M={k:v['max_abs_drift_M'] for k,v in diagnostics['conservation'].items()})
        receipt['cases']['EGF' if dose else 'vehicle'] = arm
        arm['end_NTP_mM' if expanded else 'ntp_48h_mM'] = 1000*float(stocks[names.index('NTP'),-1])
        if protection is not None:
            standard = np.asarray(case['standard_metabolic_states']).T
            if not np.array_equal(standard[:,0],np.r_[starts['standard'],np.zeros(len(laws)-1)]):
                raise ValueError('Incorrect standard-grade metabolic starting stocks')
            _, coarse_chains, coarse_error = independent_chains(rhs,seconds,laws,1e-9)
            volume = laws['DUSP6']['source_volume_L']
            standard_checks = check_chain_balance(standard,names,coarse_chains,references,volume)
            arm['reported_demand_max_relative_error'] = verify_reported_costs(case['translation_demand'],high,references)
            arm['quadrature_by_grade'] = {}
            for grade,chains,error,balances in [('standard',coarse_chains,coarse_error,standard_checks),
                                                 ('tight',high,quad_error,checks)]:
                totals = {gene:{unit:1e3*float(chains[gene][-1])*references[gene]['per_chain'][unit]/volume
                                 for unit in ('ATP_to_AMP','GTP_to_GDP')} for gene in laws}
                arm['quadrature_by_grade'][grade] = dict(**balances, max_degree4_degree8_relative_error=error,
                                                        end_concentration_cost_mM_by_gene=totals)
        if expanded:
            # Compare instantiated SBML reaction extents with the analytical flux at each reporting time.
            maximum = 0.
            for second in seconds:
                state = independent.sol(second)
                rhs(second, state)
                free = state[rhs.species.index('EIF4E')]
                for gene, law in laws.items():
                    rate = float(rhs.roadrunner[law['reaction']])
                    computed = law['kappa']*state[rhs.species.index(law['mRNA'])]*free/(law['Km']+free)*law['source_volume_L']
                    if rate <= 0. or not np.isclose(rate,computed,atol=0.,rtol=1e-12):
                        raise ValueError(f'Native gross translation extent differs for {gene}')
                    maximum = max(maximum, abs(computed/rate-1.))
            arm['native_gross_flux_max_relative_error'] = maximum
            arm['elongation_demand_mM_by_gene'] = {g:float(1e3*high[g][-1]*references[g]['per_chain']['GTP_to_GDP']
                                                                /laws[g]['source_volume_L']) for g in laws}
            receipt['translation_load'] = 'nine-genes'
        receipt['signaling_states'] = len(rhs.species)
    with args.output.open('x') as stream:
        json.dump(receipt,stream,allow_nan=False,indent=2)
        stream.write('\n')


if __name__=='__main__':
    main()
