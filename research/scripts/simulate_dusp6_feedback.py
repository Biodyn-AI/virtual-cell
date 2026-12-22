"""Predict signaling, RNA, protein and finite translation demand in MCF10A cells."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
from scipy.integrate import solve_ivp

from vhcell import glycolysis_minute_reference_v1 as glycolysis
from vhcell.broad_rna_promoters import PANEL
from vhcell.dusp6_feedback import ACTIVITY, build_feedback_sbml
from vhcell.dusp6_memory import Dusp6Memory
from vhcell.ieg_protein import NATIVE_COLUMNS, OBSERVABLE_SHA, protein_observers, protein_trace, read_observables
from vhcell.ieg_variants import VARIANTS, apply_expression_revision
from vhcell.projected_birth_forcing import native_birth_rate
from vhcell.protected_4ebp1_profile import PROTECTED_SHA, protected_flat90
from vhcell.rna_regulation_profiles import FLAT_FITS, KINETICS_FITS, PROFILE_DIGESTS, build_research_profile
from vhcell.rna_reporters import select_rna, rna_trace
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS, BoundedSparseJacobian

import predict_dusp6_gse282654 as source_model
import predict_egf_glycolysis as energy
import predict_erk_gse282654 as erk_reporter
import run_dusp6_atp_contrast_ledger_v3 as reduction
from run_dusp6_continuous_metabolism_v1 import continuous_rhs

MINUTES = [0, 15, 20, 40, 60, 90, 120, 180, 240, 300, 480, 1440, 2880]
FIT = ROOT/'results/dusp6_memory_candidate.json'
THREE_GENE_SCOPE = ('Finite multi-gene translation supports 1.56 nM EGF paired with vehicle, MYC-only transcription, '
                    'nominal glycolysis or the frozen PKM2 scenario, native starting stocks and sampling through 2880 minutes (48 h).')


def finite_protein_selection(selection, *, expanded=False):
    """Split the bound/free DUSP6 moiety from native protein observable columns."""
    supported = ('DUSP6', *NATIVE_COLUMNS) if expanded else ('DUSP6','FOS','MYC')
    genes = list(supported) if selection is None else [g.strip() for g in selection.split(',')]
    if len(set(genes)) != len(genes) or any(g not in supported for g in genes):
        raise ValueError('Select unique whole-cell amounts from '+', '.join(supported))
    return ','.join(g for g in genes if g != 'DUSP6') or None, 'DUSP6' in genes


def response_protocol(ligand, dose, minute_text, apply_regulation):
    ligand_id = {'EGF':'E', 'HGF':'HGF'}[ligand]
    minutes = [float(value) for value in minute_text.split(',')]
    if (not np.isfinite(dose) or dose < 0 or len(minutes) < 2 or minutes[0] != 0
            or not np.isfinite(minutes).all() or not np.all(np.diff(minutes) > 0)):
        raise ValueError('Use a nonnegative dose and increasing finite minutes starting at zero')
    if apply_regulation and (ligand != 'EGF' or dose != 1.56):
        raise ValueError('The metabolic intervention is calibrated only at 1.56 nM EGF')
    return ligand_id, ((dose,0.) if dose else (0.,)), minutes


def frozen_pkm2_capacity():
    calibration = (ROOT/'results/egf_glycolysis_regulation.json').read_bytes()
    digest = sha256(calibration).hexdigest()
    if digest != '6acf0667cd8e59d86c45450e165993b1719ca322705ca43d8cad52edf538805b':
        raise ValueError('PKM2 calibration mismatch')
    fitted = json.loads(calibration)['models']['PKM2_only']['fitted_parameters']
    return fitted['PKM2_effective_capacity_fraction'], digest


def metabolic_parameters(pkm2_fraction, dose):
    parameters = glycolysis.nominal_parameters()
    if pkm2_fraction is None:
        return parameters
    if dose not in (0., 1.56):
        raise ValueError('PKM2 regulation has only been fitted for the 1.56 nM contrast')
    if dose:
        from egf_glycolysis_regulation import regulated_parameters
        parameters, _ = regulated_parameters(parameters, 'PKM2_only', [np.log(pkm2_fraction)])
    return parameters


def metabolic_pulse_state(prepared):
    # Transfer all concentrations, including PPi. The last coordinate counts
    # protein births and is restarted to report production since the pulse.
    initial = prepared.copy()
    initial[-1] = 0.
    return initial


def project_metabolism(solution, coordinates, constants, grade, times, parameters, initial=None):
    """Run the existing balanced translation demand against its dose-matched baseline."""
    duration = float(times[-1])
    projected_rate = energy.birth_curve(solution.sol, coordinates.index('m_DUSP6'), coordinates.index('EIF4E'),
                                       native_birth_rate, constants, duration)
    _, rtol, atol, parent_grade = energy.PRECISIONS[grade]
    if initial is None:
        with np.load(ROOT/energy.RAW, allow_pickle=False) as baseline:
            initial = baseline[parent_grade+'_baseline_states'][:, -1].copy()
    active, omitted = reduction.reduction_indices(tuple(glycolysis.STATE_NAMES), 29)
    full_rhs = continuous_rhs(glycolysis, parameters, projected_rate, volume=constants['source_volume'])
    rhs = reduction.make_reduced_rhs(np, full_rhs, initial, active, omitted, {}, grade, glycolysis.STATE_NAMES)
    minutes = times/60.
    solved = solve_ivp(rhs, (0., minutes[-1]), initial[list(active)], t_eval=minutes, method='BDF',
                       first_step=1e-8, rtol=rtol, atol=np.array([atol]*28+[1e-32])[list(active)])
    if not solved.success or not np.array_equal(solved.t, minutes):
        raise ValueError('Metabolism integration failed: '+solved.message)
    states = reduction.expand_state(np, solved.y, initial, active)
    if not np.isfinite(states).all() or (states < 0).any():
        raise ValueError('Invalid metabolic endpoint')
    return states


def run(source, variant, settings, *, translation_scale=1., doses=(1.56, 0., 3.12), report_protein_pool=False, pkm2_fraction=None,
        ligand_id='E', requested_minutes=None, requested_rna=None, deprivation_minutes=0.,
        requested_proteins=None, expression_variant='native', three_gene_load=False, reference_sbml=None, expanded_load=False, protein_renewal=False):
    multi_gene_load = three_gene_load or expanded_load
    for path in (energy.RAW, erk_reporter.AUDIT):
        expected = energy.PINS[energy.RAW] if path == energy.RAW else erk_reporter.AUDIT_SHA
        if sha256((ROOT/path).read_bytes()).hexdigest() != expected:
            raise ValueError('Parent checksum mismatch: '+path)
    reporter = json.loads((ROOT/erk_reporter.AUDIT).read_bytes())['source_erk_species']
    xml = ET.fromstring(source)
    volumes = {e.get('id'):float(e.get('size')) for e in xml.iterfind('.//{*}compartment')}
    locations = {e.get('id'):e.get('compartment') for e in xml.iterfind('.//{*}species')}
    variant_sha256 = sha256(variant.encode()).hexdigest()
    expected_species = set(locations) | {ACTIVITY}
    if variant_sha256 == PROTECTED_SHA or variant_sha256 in {PROFILE_DIGESTS[name] for name in ('mixed-cycle', *FLAT_FITS, *KINETICS_FITS)}:
        from vhcell.e2f_cycle_promoters import DRIVER
        expected_species.add(DRIVER)
    if 'FOS' in VARIANTS[expression_variant]:
        from vhcell.fos_refractory import AVAILABLE
        expected_species.add(AVAILABLE)
    if multi_gene_load:
        requested_proteins, include_dusp6 = finite_protein_selection(requested_proteins,expanded=expanded_load)
        if requested_rna is None:
            import simulate_ieg_translation_metabolism as finite
            requested_rna = ','.join((*finite.GENES, *finite.EXTRA_REACTIONS) if expanded_load else finite.GENES)
    observable_table = (read_observables(ROOT/'data/sparced/input_files/Observables.txt')
                        if requested_proteins is not None else None)
    params = {e.get('id'):float(e.get('value')) for e in xml.iterfind('.//{*}parameter')}
    constants = dict(kappa=translation_scale*params['k94_1'], Km=params['k94_2'], source_volume=volumes['Cytoplasm'],
                     concentration_unit='nM', clock_unit='source_second', provenance='native SPARCED vTL92')
    reduction.validate_reduction(glycolysis)
    report = dict(parameters=vars(settings), source_sha256=sha256(source.encode()).hexdigest(),
                  variant_sha256=variant_sha256, fit_sha256=sha256(FIT.read_bytes()).hexdigest(),
                  metabolic_state_names=[*glycolysis.STATE_NAMES,'PPi_accounting','protein_birth_meter'],
                  metabolic_state_units=['M']*28+['mol'], cases=[], metabolic_times_minutes=[1440,2880])
    if requested_minutes is not None:
        report['ligand'] = 'EGF' if ligand_id == 'E' else 'HGF'
        report['metabolic_times_minutes'] = requested_minutes[1:]
    if multi_gene_load:
        if (requested_minutes is None or requested_minutes[-1] > 2880. or ligand_id != 'E'
                or tuple(doses) != (1.56,0.) or expression_variant != 'myc_only' or deprivation_minutes
                or (pkm2_fraction is not None and pkm2_fraction != frozen_pkm2_capacity()[0]) or translation_scale != 1.):
            raise ValueError(THREE_GENE_SCOPE)
        import simulate_ieg_translation_metabolism as finite
        from dusp6_initial_stock_sensitivity import FORMS
        ledger, ledger_digest = finite.load_reference_ledger()
        laws, references, lengths, initial_finite = finite.funding_inputs(variant,ledger,reference_sbml=reference_sbml,expanded=expanded_load)
        report.update(metabolic_times_minutes=requested_minutes, metabolic_state_names=[*finite.NAMES[:28], *[g+'_meter' for g in lengths]],
                      metabolic_state_units=['M']*28+['mol']*len(lengths),
                      translation_load={'profile':'nine-genes' if expanded_load else 'three-genes', 'MANE_Select':references,
                                        'reference_ledger_sha256':ledger_digest, 'DUSP6_pool_forms':FORMS,
                                        'volume_L':laws['DUSP6']['source_volume_L'],
                                        'scope':'Finite glycolysis with NTP/NDP GTP/GDP proxies. One-way translation forcing.'})
        if expanded_load:
            report['translation_load'].update(MANE_audit_sha256=finite.MANE_AUDIT_SHA, translation_reactions=laws)
    renewal_preparation = {}
    if protein_renewal:
        from run_ieg_translation_demand import audit_laws
        from simulate_ieg_translation_metabolism import EXTRA_REACTIONS
        from vhcell.protein_renewal import project_renewal, source_birth, load_reference_rates
        if requested_minutes is None or ligand_id != 'E':
            raise ValueError('The pulse-SILAC observer requires a sampled EGF and vehicle protocol')
        renewal_rates, digest = load_reference_rates(ROOT/'results/protein_renewal_reference.json')
        renewal_laws = audit_laws(variant,{g:EXTRA_REACTIONS[g] for g,_,_ in renewal_rates})
        report['protein_renewal'] = dict(profile='ly-pulse',reference_sha256=digest,units='fold of original basal protein stock',
                effective_half_hours={g:{label:h/3600. for gene,label,h in renewal_rates if gene==g} for g in renewal_laws},
                scope='Passive protein observation with basal-balanced synthesis. Transformed half-times reported as sensitivity.')
    preparation_cache = {}
    for dose in doses:
        requested = {name:dose if name==ligand_id and not deprivation_minutes else 0. for name in LIGANDS}
        rhs = ConcentrationRHS(variant, requested)
        rna_coordinates = select_rna(rhs.species, requested_rna) if requested_rna is not None else {}
        if set(rhs.species) != expected_species:
            raise ValueError('Unexpected source or expression-revision state coordinates')
        proteins = (protein_observers(observable_table, requested_proteins, rhs.species, locations, volumes)
                    if observable_table is not None else {})
        if multi_gene_load and include_dusp6:
            proteins['DUSP6'] = [(rhs.species.index(n),volumes[locations[n]]) for n in FORMS]
        source_model.verify_ligands(requested, {n:float(rhs.initial_state[rhs.species.index(n)]) for n in LIGANDS},
                                    {n:volumes[locations[n]] for n in LIGANDS})
        minutes = requested_minutes if requested_minutes is not None else (MINUTES if dose != 3.12 else MINUTES[:-2])
        with_metabolism = requested_minutes is not None or dose != 3.12
        seconds = np.array(minutes)*60.
        # HGF trajectories require tighter tolerances to reproduce all 1,197 states.
        high_precision = ligand_id == 'HGF' or expression_variant != 'native'
        tolerances = {'standard':1e-9, 'tight':1e-11} if high_precision else source_model.TOLERANCES
        for grade, rtol in tolerances.items():
            initial_signal = rhs.initial_state.copy()
            initial_metabolism = None
            atol = 1e-14 if high_precision else 1e-12
            if protein_renewal:
                basal_birth = source_birth(rhs.initial_state,rhs.species,renewal_laws)
                renewal_start = np.ones(len(renewal_rates))
            if deprivation_minutes:
                from vhcell.preincubation import preincubate, add_ligand_bolus
                if grade not in preparation_cache:
                    duration = deprivation_minutes*60.
                    before = preincubate(rhs,duration,rtol=rtol,atol=atol,dense_output=True)
                    carry = project_metabolism(before, rhs.species, constants, grade, np.array([duration]),
                                               metabolic_parameters(None,0.))[:,-1]
                    preparation_cache[grade] = (before.y[:,-1].copy(),carry,rhs.species)
                    if protein_renewal:
                        renewal_preparation[grade] = project_renewal(before,rhs.species,renewal_laws,renewal_rates,
                                                                     basal_birth,renewal_start,[0.,duration])[:,-1]
                    del before
                conditioned, stocks, ids = preparation_cache[grade]
                if protein_renewal:
                    renewal_start = renewal_preparation[grade]
                if rhs.species != ids:
                    raise ValueError('Prepared and response state coordinates differ')
                initial_signal = add_ligand_bolus(ids,conditioned,ligand_id,dose)
                initial_metabolism = metabolic_pulse_state(stocks)
                if grade == 'tight' and 'preparation' not in report:
                    pre_signal, pre_stocks, _ = preparation_cache['standard']
                    errors = [energy.scaled(np,pre_signal,conditioned,1e-9),*energy.metabolic_error(np,pre_stocks,stocks)]
                    if max(errors)>1:
                        raise ValueError(f'Preparation convergence: {errors}')
                    report['preparation'] = dict(minutes=deprivation_minutes,
                        free_ligands_before_bolus_nM={n:float(conditioned[ids.index(n)]) for n in LIGANDS},
                        pre_bolus_metabolic_states=stocks.tolist(), maximum_scaled_error=max(errors))
            sol = solve_ivp(rhs, (0., seconds[-1]), initial_signal, t_eval=seconds, method='BDF',
                            jac=BoundedSparseJacobian(rhs), dense_output=with_metabolism, rtol=rtol, atol=atol)
            if not sol.success or not np.array_equal(sol.t, seconds) or not np.isfinite(sol.y).all():
                raise ValueError('Signaling integration failed: '+sol.message)
            outputs = erk_reporter.project(sol.y.T, list(rhs.species), reporter, volumes,
                                           [params['k2812_'+str(i)] for i in (3,4,5,6)])
            # Verify the metabolic forcing against the live SBML translation reaction.
            for time, state in zip(seconds, sol.y.T):
                rhs(time, state)
                translated = native_birth_rate(float(state[rhs.species.index('m_DUSP6')]),
                                              float(state[rhs.species.index('EIF4E')]), **constants)
                if not np.isclose(translated, rhs.roadrunner['vTL92']*1e-9, rtol=1e-12, atol=0.):
                    raise ValueError('Metabolic demand and current vTL92 disagree')
            forms = ('MKP3','pERK_MKP3','ppERK_MKP3') if report_protein_pool else ('MKP3',)
            for name in (ACTIVITY, *forms, 'ag_DUSP6'):
                outputs[name] = sol.y[rhs.species.index(name)].tolist()
            activity = np.asarray(outputs[ACTIVITY])
            if activity.min() < -1e-12 or activity.max() > 1+1e-12:
                raise ValueError('Activity outside the unit interval')
            if not np.allclose(outputs['ag_DUSP6'], outputs['ag_DUSP6'][0], atol=1e-16, rtol=0):
                raise ValueError('Promoter equilibrium lost')
            row = dict(dose_nM=dose, minutes=minutes, **outputs)
            if protein_renewal:
                renewed = project_renewal(sol,rhs.species,renewal_laws,renewal_rates,basal_birth,renewal_start,seconds)
                if grade=='standard':
                    coarse_renewal = renewed
                else:
                    error = float(np.max(abs(renewed/coarse_renewal-1.)))
                    if not np.isfinite(error) or error>1e-5:
                        raise ValueError('Protein renewal did not converge across source solver precisions')
                    row['renewal_max_standard_tight_relative_error'] = error
                    row['protein_renewal'] = {g:{label:renewed[i].tolist() for i,(gene,label,_) in enumerate(renewal_rates)
                                                 if g==gene} for g in renewal_laws}
            if with_metabolism:
                if multi_gene_load:
                    states, diagnostics = finite.funding_simulation(sol, rhs.species, laws, lengths,
                                           initial_finite[grade], grade, True, minutes=requested_minutes,
                                           parameters=metabolic_parameters(pkm2_fraction,dose), max_minutes=2880.)
                    row['finite_translation_diagnostics'] = diagnostics
                    row['translation_demand'] = {}
                    for i,gene in enumerate(lengths):
                        chains = states[28+i]
                        cost = {unit+'_mol':(chains*count).tolist()
                                for unit,count in references[gene]['per_chain'].items()}
                        row['translation_demand'][gene] = {'gross_chain_birth_mol':chains.tolist(), **cost}
                else:
                    states = project_metabolism(sol, rhs.species, constants, grade, np.array(report['metabolic_times_minutes'])*60.,
                                                metabolic_parameters(pkm2_fraction, dose), initial=initial_metabolism)
                row['metabolic_states'] = states.T.tolist()
            if grade == 'standard':
                previous = sol.y.copy()
                if with_metabolism:
                    previous_metabolism = states.copy()
            else:
                row['standard_tight_scaled_signal_error'] = energy.scaled(np, previous, sol.y, 1e-9)
                errors = [row['standard_tight_scaled_signal_error']]
                if with_metabolism:
                    row['standard_tight_scaled_metabolic_errors'] = (
                        (energy.scaled(np,previous_metabolism[:28],states[:28],1e-10),
                         energy.scaled(np,previous_metabolism[28:],states[28:],1e-26))
                        if multi_gene_load else energy.metabolic_error(np, previous_metabolism, states))
                    errors.extend(row['standard_tight_scaled_metabolic_errors'])
                    # Retain both integrated ledgers for the independent protected-model funding audit.
                    if multi_gene_load and variant_sha256 == PROTECTED_SHA:
                        row['standard_metabolic_states'] = previous_metabolism.T.tolist()
                if max(errors) > 1:
                    raise ValueError(f'Convergence at {dose:g} nM: {errors}')
                if rna_coordinates:
                    row['RNA'] = rna_trace(sol.y,rna_coordinates, absolute_tolerance=atol)
                if proteins:
                    row['total_protein'] = protein_trace(sol.y, proteins)
                    if observable_table is not None:
                        report['protein_observables_sha256'] = OBSERVABLE_SHA
                report['cases'].append(row)
            print(f'{dose:g} nM {grade} finished', file=sys.stderr, flush=True)
            del sol
    if requested_minutes is not None and len(doses) == 2:
        treated, vehicle = report['cases']
        report['treated_over_vehicle'] = {
            name: (np.asarray(treated[name])/vehicle[name]).tolist()
            for name in ('m_DUSP6_nM','D_nmol','MKP3')}
        for index, name in enumerate(report['metabolic_state_names']):
            numerator = [row[index] for row in treated['metabolic_states']]
            reference = [row[index] for row in vehicle['metabolic_states']]
            report['treated_over_vehicle'][name] = [a/b if b > 0 else None for a,b in zip(numerator,reference)]
    return report


def main(*, select_egf_profile=False):
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--output', type=Path, help='New JSON file for the registered experiment')
    choice.add_argument('--export-sbml', type=Path, help='New SBML file for use with other solvers')
    parser.add_argument('--protein-scenario', choices=('high_translation','slow_degradation'),
                        help='Sensitivity assuming the whole measured peptide pool is modeled DUSP6')
    parser.add_argument('--with-pkm2-regulation', action='store_true',
                        help='Apply the Hillis-calibrated PKM2 capacity in the 1.56 nM metabolic arm')
    parser.add_argument('--ligand', choices=('EGF','HGF'), help='Ligand for a custom bolus and paired vehicle run')
    parser.add_argument('--dose-nm', type=float, help='Initial ligand concentration in nM')
    parser.add_argument('--minutes', help='Output times, e.g. 0,15,40,90,180,300')
    parser.add_argument('--rna-genes', help='Additional native RNA output symbols, comma-separated, or all')
    parser.add_argument('--total-proteins', help='Whole-cell amounts and own-baseline folds, e.g. FOS,MYC. Finite multi-gene loads also support DUSP6.')
    parser.add_argument('--expression-variant', choices=tuple(VARIANTS),
                        help='Optional gene-specific transcription revisions on the DUSP6 background')
    parser.add_argument('--rna-regulation', choices=('selected',*PROFILE_DIGESTS),
                        help='Broad RNA regulation on EGF. Research profiles use registered, study-specific calibrations.')
    parser.add_argument('--protein-feedback', choices=('protected-4ebp1',),
                        help='Slow turnover of EIF4EBP1 bound to EIF4E and rebalance their native basal births on flat90')
    parser.add_argument('--deprivation-minutes', type=float, default=0.,
                        help='Optional interval with no added ligands before the custom bolus')
    parser.add_argument('--translation-load', choices=('dusp6','three-genes','nine-genes'), default='dusp6',
                        help='Fund DUSP6, three reference chains or nine reference chains with finite nucleotide stocks')
    parser.add_argument('--protein-renewal',choices=('ly-pulse',),
                        help='Add balanced EIF4EBP1 and GRB2 stock observers from published pulse-SILAC half-times')
    args = parser.parse_args()
    args.rna_regulation = args.rna_regulation or ('flat90' if args.protein_feedback else 'selected')
    if args.protein_feedback and args.rna_regulation != 'flat90':
        parser.error('protected-4ebp1 requires its calibrated flat90 RNA profile')
    multi_gene = args.translation_load in ('three-genes','nine-genes')
    research = args.rna_regulation != 'selected'
    if args.expression_variant is None:
        args.expression_variant = 'myc_only' if (select_egf_profile or multi_gene or research) and args.ligand != 'HGF' else 'native'
    if research and (args.ligand == 'HGF' or args.expression_variant != 'myc_only' or args.protein_scenario):
        parser.error('RNA research profiles require the frozen EGF MYC-only background and native DUSP6 protein rates')
    if multi_gene:
        args.ligand = 'EGF' if args.ligand is None else args.ligand
        args.dose_nm = 1.56 if args.dose_nm is None else args.dose_nm
        args.minutes = '0,15,40,90,180,300' if args.minutes is None else args.minutes
        if (args.export_sbml or args.expression_variant != 'myc_only' or args.ligand != 'EGF'
                or args.dose_nm != 1.56 or args.protein_scenario or args.deprivation_minutes):
            parser.error(THREE_GENE_SCOPE)
    if (not np.isfinite(args.deprivation_minutes) or args.deprivation_minutes < 0
            or (args.deprivation_minutes and (args.ligand is None or args.export_sbml))):
        parser.error('Use a nonnegative deprivation interval with a custom simulation')
    if (args.rna_genes is not None or args.total_proteins is not None) and args.export_sbml:
        parser.error('RNA and protein sampling require --output')
    custom_args = (args.ligand, args.dose_nm, args.minutes)
    custom = None
    if any(value is not None for value in custom_args):
        if args.export_sbml or any(value is None for value in custom_args):
            parser.error('Use --ligand, --dose-nm and --minutes together with --output')
        custom = response_protocol(*custom_args, args.with_pkm2_regulation)
        if multi_gene and custom[2][-1] > 2880.:
            parser.error(THREE_GENE_SCOPE)
    if args.with_pkm2_regulation and args.export_sbml:
        parser.error('SBML export covers signaling. Use --output for coupled glycolysis.')
    if args.protein_renewal and (args.export_sbml or not custom or args.ligand!='EGF'):
        parser.error('The pulse-SILAC observer requires a custom sampled EGF protocol with --output')
    fit = json.loads(FIT.read_bytes())
    if not fit['passed']:
        raise ValueError('Expression fit checks failed')
    settings = Dusp6Memory(**fit['parameters'])
    source = (ROOT/source_model.SOURCE).read_text()
    variant = build_feedback_sbml(source, settings)
    variant, expression_fits = apply_expression_revision(variant, args.expression_variant, ROOT/'results')
    reference_sbml = variant
    if research:
        variant, rna_evidence = build_research_profile(reference_sbml,args.rna_regulation,ROOT/'results')
    if args.protein_feedback:
        variant, protein_evidence = protected_flat90(variant, ROOT/'results')
    scenario = None
    if args.protein_scenario:
        from vhcell.dusp6_protein_flux import protein_variant
        from dusp6_initial_stock_sensitivity import ASSAY, FILES
        assay = (ROOT/ASSAY).read_bytes()
        if sha256(assay).hexdigest() != FILES[ASSAY]:
            raise ValueError('Protein assay identity mismatch')
        variant, scenario = protein_variant(variant, args.protein_scenario, json.loads(assay)['comparison'])
    if args.export_sbml:
        with args.export_sbml.open('x') as stream:
            stream.write(variant)
    else:
        if research and args.rna_genes is None:
            panel = (*PANEL, *rna_evidence.get('additional_rna_genes', ()))
            genes = ('DUSP6','FOS','MYC',*panel) if multi_gene else panel
            args.rna_genes = ','.join(genes)
        options = dict(requested_rna=args.rna_genes, deprivation_minutes=args.deprivation_minutes,
                       requested_proteins=args.total_proteins, expression_variant=args.expression_variant, three_gene_load=multi_gene,
                       expanded_load=args.translation_load == 'nine-genes', protein_renewal=args.protein_renewal is not None)
        if research and multi_gene:
            options['reference_sbml'] = reference_sbml
        regulation_digest = None
        if scenario:
            options.update(translation_scale=scenario['translation_scale'], doses=(1.56, 0.), report_protein_pool=True)
        if args.with_pkm2_regulation:
            fraction, regulation_digest = frozen_pkm2_capacity()
            options.update(doses=(1.56, 0.), pkm2_fraction=fraction)
        if custom:
            options.update(ligand_id=custom[0], doses=custom[1], requested_minutes=custom[2])
        results = run(source, variant, settings, **options)
        if research:
            results['rna_regulation'] = rna_evidence
        if args.protein_feedback:
            results['protein_feedback'] = protein_evidence
        if select_egf_profile or research:
            results['expression_variant'] = args.expression_variant
        if expression_fits:
            results['expression_revisions'] = expression_fits
        if args.with_pkm2_regulation:
            results['treated_PKM2_capacity_fraction'] = options['pkm2_fraction']
            results['regulation_fit_sha256'] = regulation_digest
        if scenario:
            results['protein_stock_assumption'] = scenario
        with args.output.open('x') as stream:
            json.dump(results, stream, allow_nan=False, separators=(',',':'))
            stream.write('\n')


if __name__ == '__main__':
    main()
