"""Opt-in finite nucleotide simulation using MANE DUSP6, FOS and MYC chain demand."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

import predict_egf_glycolysis as energy
import run_dusp6_atp_contrast_ledger_v3 as reduction
from run_dusp6_continuous_metabolism_v1 import continuous_rhs, FORMAL_P, ROLE_STATES
from run_ieg_translation_demand import audit_laws, REFERENCE_IDS, TIMES
from vhcell import glycolysis_minute_reference_v1 as core
from vhcell.dusp6_feedback import build_feedback_sbml
from vhcell.dusp6_memory import Dusp6Memory
from vhcell.protected_4ebp1_profile import PROTECTED_SHA, SCALES
from vhcell.ieg_translation_demand import chain_cost
from vhcell.ieg_variants import apply_expression_revision
from vhcell.projected_birth_forcing import native_birth_rate
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS, BoundedSparseJacobian

GENES = ('DUSP6','FOS','MYC')
# Each source mRNA supplies one gross chain even when its product joins a lumped protein pool.
EXTRA_REACTIONS = {'ATR': ('vTL5','k7','ATRinac'), 'EIF4EBP1': ('vTL123','k125','EIF4EBP1'),
                   'GRB2': ('vTL70','k72','G2'), 'MAPK1': ('vTL116','k118','ERK'),
                   'RPS6KA4': ('vTL96','k98','RSK'), 'TNFRSF10A': ('vTL32','k34','R')}
MANE_AUDIT_SHA = 'd26e5eaeca07b06143e9094cb577bf9e8dea7bb25f13c27f4ec2085ff26b49f9'
NAMES = [*core.STATE_NAMES, 'PPi_accounting', *[g+'_meter' for g in GENES]]
POOLS = {'adenylates': ['ATP','ADP','AMP'], 'proxy_nucleotides': ['NTP','NDP'],
         'nicotinamides': ['NAD','NADH'], 'creatine': ['Phosphocreatine','Creatine']}


def extra_chain_references():
    """Match each MANE Select protein pair to both counted sequence records."""
    body = (ROOT/'results/mane_sequence_audit.json').read_bytes()
    if sha256(body).hexdigest() != MANE_AUDIT_SHA:
        raise ValueError('MANE sequence audit checksum mismatch')
    source = json.loads(body)
    records = {row['accession']:row['composition'] for archive in ('refseq_protein.faa.gz','ensembl_protein.faa.gz')
               for row in source['selected_fasta_records'][archive]}
    references = {}
    for gene in EXTRA_REACTIONS:
        pairs = [r['protein'] for r in source['paired_RefSeq_Ensembl_comparisons']
                 if r['symbol'] == gene and r['MANE_status'] == 'MANE Select']
        if len(pairs) != 1 or pairs[0]['status'] != 'identical_reference_pair':
            raise ValueError(f'Expected one matching MANE Select protein pair for {gene}')
        ids, digests = pairs[0]['accessions'], pairs[0]['sequence_sha256_compared']
        length = records[ids[0]]['length']
        if (len(ids) != 2 or digests != [digests[0]]*2 or
                any(records[i]['sha256_normalized'] != digests[0] or
                    sum(records[i]['standard_amino_acid_counts'].values()) != length or
                    records[i]['length'] != length for i in ids)):
            raise ValueError(f'Protein length or sequence differs between reference records for {gene}')
        references[gene] = dict(accession=ids[0], sequence_sha256=digests[0], residues=length,
                                per_chain=chain_cost(length), identical_MANE_Select_RefSeq_Ensembl=ids)
    return references


def finite_rhs(parameters, births, volume, lengths, three_genes, *, chain_costs=None):
    """Load the verified DUSP6 sink once and add the requested gene-specific translation reactions."""
    if lengths['DUSP6'] != 381:
        raise ValueError('The audited DUSP6 sink requires the 381-residue reference')
    read_births = lru_cache(maxsize=1)(births)
    legacy = continuous_rhs(core, parameters, lambda seconds: float(read_births(seconds)['DUSP6']), volume=volume)
    costs = {g:chain_cost(n) for g,n in lengths.items()}
    if chain_costs is not None:
        if set(chain_costs) != set(lengths) or not three_genes:
            raise ValueError('Isoform costs require each enabled chain in a multi-chain run')
        for gene, cost in chain_costs.items():
            if set(cost) != {'ATP_to_AMP','GTP_to_GDP'}:
                raise ValueError(f'Incomplete isoform costs for {gene}')
            atp,gtp = cost['ATP_to_AMP'],cost['GTP_to_GDP']
            if not np.isfinite([atp,gtp]).all() or atp < 1. or not isclose(gtp,2*(atp-1.),abs_tol=1e-10,rel_tol=1e-12):
                raise ValueError(f'Invalid average chain stoichiometry for {gene}')
        costs = chain_costs
    extra_genes = [g for g in lengths if g != 'DUSP6']
    # The parent already debits 381 residues for DUSP6. Apply only its cost difference.
    baseline_dusp6 = chain_cost(lengths['DUSP6'])
    additional_costs = {g:costs[g] for g in extra_genes}
    if chain_costs is not None:
        additional_costs['DUSP6'] = {k:v-baseline_dusp6[k] for k,v in costs['DUSP6'].items()}
    currency_indices = {role:NAMES.index(state) for role,state in ROLE_STATES.items()}

    def derivative(minute, state):
        existing = legacy(minute, state[:29])
        answer = np.r_[existing, np.zeros(len(extra_genes))]
        if three_genes:
            rates = read_births(float(minute)*60.)
            extra = np.array([rates[g] for g in extra_genes], dtype=float)
            if not np.isfinite(extra).all() or (extra < 0).any():
                raise ValueError('Invalid gross translation rates')
            if extra.any() and min(state[currency_indices['ATP']],state[currency_indices['GTP']]) <= 0:
                raise ValueError('Finite stocks cannot fund the requested translation load')
            # These additional terms are net of the original DUSP6 debit.
            atp, gtp = [sum(rates[g]*cost[key] for g,cost in additional_costs.items())*60./volume
                        for key in ('ATP_to_AMP','GTP_to_GDP')]
            for role, per_minute in [('ATP',-atp),('AMP',atp),('PPi',atp),('GTP',-gtp),('GDP',gtp),('Pi',gtp)]:
                answer[currency_indices[role]] += per_minute
            answer[29:] = 60.*extra
        return answer

    return derivative


def funding_simulation(signal, species, laws, lengths, initial, grade, three_genes, minutes=None,
                       *, parameters=None, max_minutes=300., zero_glucose_solver=False, chain_costs=None,
                       bounded_numeric_jacobian=False, stop_at_ntp_reserve=False, positive_stock=None,
                       stop_at_atp_reserve=False):
    """Query the full current signaling state for each metabolic rate evaluation."""
    minutes = TIMES/60. if minutes is None else np.asarray(minutes,dtype=float)
    if (minutes.ndim != 1 or len(minutes) < 2 or not np.isfinite(minutes).all()
            or minutes[0] != 0. or np.any(np.diff(minutes) <= 0.) or minutes[-1] > max_minutes):
        raise ValueError(f'Use finite translation sampling times starting at zero and ending by {max_minutes:g} minutes')
    if tuple(lengths) != tuple(laws) or next(iter(lengths), None) != 'DUSP6':
        raise ValueError('Translation rates and chain meters must have matching DUSP6-first order')
    names = [*NAMES[:28], *[g+'_meter' for g in lengths]]
    duration = float(minutes[-1])
    eif4e = species.index('EIF4E')
    indices = {g:species.index(law['mRNA']) for g,law in laws.items()}
    constants = {g:dict(kappa=law['kappa'], Km=law['Km'], source_volume=law['source_volume_L'],
                        concentration_unit='nM', clock_unit='source_second', provenance=law['reaction'])
                 for g,law in laws.items()}
    volume = laws['DUSP6']['source_volume_L']
    if not all(law['source_volume_L'] == volume for law in laws.values()) or volume != 5.25e-12:
        raise ValueError('Source and target compartment volumes differ')

    def birth_fluxes(seconds):
        if not 0. <= seconds <= 60.*duration:
            raise ValueError('Dense source extrapolation')
        state = signal.sol(seconds)
        return {g:native_birth_rate(float(state[index]), float(state[eif4e]), **constants[g])
                for g,index in indices.items()}

    if parameters is None:
        parameters = core.nominal_parameters()
    model_rhs = finite_rhs(parameters, birth_fluxes, volume, lengths, three_genes, chain_costs=chain_costs)
    # Keep the exact five constant zero-derivative core coordinates fixed, as
    # in the validated reduction. All biological stocks and all meters are
    # returned in full order for conservation, positivity and reporting.
    active29, omitted = reduction.reduction_indices(tuple(core.STATE_NAMES),29)
    active = list(active29) + list(range(29,len(names)))
    initial_full = np.r_[initial, np.zeros(len(lengths)-1)]
    def reduced(minute, values):
        state = initial_full.copy()
        state[active] = values
        calculated = model_rhs(minute, state)
        if not np.all(calculated[list(omitted)] == 0.):
            raise ValueError('Expected fixed coordinates are dynamic')
        return calculated[active]

    _, rtol, atol, _ = energy.PRECISIONS[grade]
    solver_options = dict(method='BDF', dense_output=True, first_step=min(1e-8,duration), rtol=rtol,
                          atol=np.array([atol]*28+[1e-32]*len(lengths))[active])
    if (positive_stock is not None or stop_at_atp_reserve) and not stop_at_ntp_reserve:
        raise ValueError("The long-run options require the nucleotide-reserve solver")
    if stop_at_ntp_reserve:
        if zero_glucose_solver:
            raise ValueError("The nucleotide event requires the original concentration coordinates")
        from vhcell.finite_metabolic_solver import solve_until_ntp_reserve
        solution = solve_until_ntp_reserve(reduced, (0.,duration), initial_full[active], solver=solve_ivp,
                                          ntp_index=active.index(names.index("NTP")),
                                          positive_index=active.index(names.index(positive_stock)) if positive_stock else None,
                                          companion_index=active.index(names.index("ATP")) if stop_at_atp_reserve else None,
                                          **solver_options)
    elif zero_glucose_solver:
        from vhcell.finite_metabolic_solver import solve_zero_glucose
        if initial_full[names.index('Glucose_media')] != 0.:
            raise ValueError('The zero-glucose solver requires a zero extracellular glucose boundary')
        solution = solve_zero_glucose(reduced, (0.,duration), initial_full[active], solver=solve_ivp,
                                      glucose_index=active.index(names.index('Glucose')), **solver_options)
    else:
        if bounded_numeric_jacobian:
            # The default adaptive finite differences can grow without bound in silent
            # nucleotide columns. Fixed positive perturbations preserve their domains.
            from vhcell.finite_metabolic_solver import bounded_jacobian
            solver_options["jac"] = bounded_jacobian(reduced, solver_options["atol"]/rtol)
        solution = solve_ivp(reduced, (0.,duration), initial_full[active], **solver_options)
    stopped = stop_at_ntp_reserve and solution.status == 1
    if not solution.success or (not stopped and solution.t[-1] != duration):
        raise ValueError('Finite setup failed integration: '+solution.message)
    if stopped:
        minutes = np.union1d(minutes[minutes < solution.t[-1]], [solution.t[-1]])
    # Inspect every accepted endpoint and additionally the midpoint of every
    # step and exact scientific reporting times; these are sampled diagnostics.
    audit_grid = np.union1d(np.union1d(solution.t,(solution.t[1:]+solution.t[:-1])/2),minutes)
    audit_states = np.repeat(initial_full[:,None], len(audit_grid), axis=1)
    audit_states[active] = solution.sol(audit_grid)
    if not np.isfinite(audit_states).all() or (audit_states < 0.).any():
        raise ValueError('Nonfinite or negative metabolic stocks on audited trajectory')
    residuals = {}
    for label, included in {**POOLS, 'formal_phosphorus_including_PPi': FORMAL_P}.items():
        weights = np.array([included.get(n,0) if isinstance(included,dict) else int(n in included) for n in names])
        if np.any(weights[:27] @ np.asarray(core.STOICHIOMETRY)):
            raise ValueError(f'Core reactions do not preserve {label}')
        total = weights @ audit_states
        drift = float(np.max(np.abs(total-total[0])))
        if drift > 1e-10+1e-7*total[0]:
            raise ValueError(f'Pool drift for {label} exceeds numerical tolerance')
        residuals[label] = {'initial_M': float(total[0]), 'max_abs_drift_M': drift}
    positions = np.searchsorted(audit_grid, minutes)
    extra = {}
    if stop_at_atp_reserve:
        extra["reserve_currency"] = min(("ATP", "NTP"), key=lambda n: audit_states[names.index(n), -1]) if stopped else None
        extra["terminal_atp_reserve_M"] = 1.e-9
    return audit_states[:,positions], {**extra,
        **({"metabolic_minutes": minutes.tolist(), "reserve_crossing_minutes": float(solution.t[-1]) if stopped else None,
            "terminal_ntp_reserve_M": 1.e-9} if stop_at_ntp_reserve else {}),
        'accepted_steps': len(solution.t)-1, 'audited_times':len(audit_grid),
        'min_currency_M':{n:float(np.min(audit_states[NAMES.index(n)]))
                          for n in ('ATP','AMP','NTP','NDP','Phosphate','PPi_accounting')},
        'conservation':residuals}


def load_reference_ledger():
    """Load the verified MYC-only birth ledger and its MANE sequence identities."""
    body = (ROOT/'results/myc_only_translation_demand.json').read_bytes()
    digest = sha256(body).hexdigest()
    if digest != '442679bba5c648229ce2abc4ac1c3e06c2714b8ded25ce10b232c823d795594d':
        raise ValueError('MYC-only reference translation ledger checksum mismatch')
    return json.loads(body), digest


# The independent kinase challenges enrolled these additional SBML models.
# All nine translation reactions must also match the reference by identity and rate.
KINASE_RESPONSE_MODELS = {
    'Sustained TGF-beta with EMT MYC, Johnson study omitted': '4ff1ceb6781bd7a6bcf0b5cab88f7241fcd06101f5a5e6c88862b4ef0222c396',
    'Thirteen-study sustained TGF-beta': '0478f1a4651b70c70bc9606cc0e83abe09077ab12d7bfca9132f927e5d865ff6',
    'Thirteen-study sustained TGF-beta with EMT MYC': '1ebccc1ea07b1b5c0966935f4011cb98f4be25a105be6dd88db24bc100693bd2',
    'Shared OSM, EGF and oxygen RNA responses': '97615c5efb7b78131ccb56df2140085bf6b90cb9adc3dbf6287f7336b784c8a5',
    'OSM and EGF with ten-fragment donors': 'daabc0a836e7beee9e0ebfacfcfe3e460eb3284f01ab37d197bb5c8308906eed',
    'OSM and EGF with twenty-fragment donors': '01a4d31ba4e2775b7d0c588a20ff55d6b270fad12d4f9e45bed8045b644d8611',
    'OSM and EGF with clock-specific TPM donors': 'fcf2fab4091d1e098191d4859968277badd998b0503296f3dcd13744d885d2db',
    'Cross-laboratory sustained TGF-beta': '9e61af5389b8350c47d3925fde61134252bb7288bd3d4f2041d5b41d221c4b01',
    'Cross-laboratory sustained TGF-beta with EMT MYC': 'c4e4c5e77ebe5bc2b16dd3c867cea9df6155e48dbe90aaa414dd732e7eed4d3e',
    'Six-day sustained TGF-beta full': '406f85e8ad215dc8af33b7bbeca2feacf2a073924e8343fa05ab5266b7ac69b1',
    'Weighted TGF-beta with native EMT-dependent MYC production': '595d94d9f55f641775b4e6773c2fb32030cab34e670da19fbd246a4bca16f51a',
    'Six-day sustained TGF-beta weighted': '4487f277d4d49e933eb90ebce16642d001b6c1b36a08dd605a8337a1c78139d7',
    'Time-dependent OSM and EGF transcription': '9213895b2d8e5c747dcaee8e0a3d259e9a492ec5b5319c16a958d4c9f1830dba',
    'OSM pSTAT3 transcription': '52af419aac13c51161a63cab7352180cf927d3f95ba74483a5db257c46dfa8ec',
    'EGF and TGF-beta direct coexposure': '7f0e7da56e467bc0c65579f28a47c35872bc22fa1e9dd3a4cd26d55d45a8026b',
    'EGF and TGF-beta persistent coexposure': '3e0065d00e17e115eb8377357ab707cad3f2780b74fcd7c3720ddfe1565b509c',
    'TGF-beta SMAD and MYC repression': '7494eff8d85cc4e7d642c81a08961868b168308945a0443da2e5a5ca0fe8b282',
    'TGF-beta nuclear SMAD RNA input': '13cb7a79f60dd4fe0299956433982370244f06f264d61a2d9fbe1180c9ce6b54',
    'MK-2206 FOXO-CDKN1B': 'd957d296b1b74eb3a7177ce6738720a4a3eb28d0c492ecc5e06013733e434773',
    'HGF MET-bound PLC': '3535284a23ecb4dda8324c761806bb43a9515118b923244b9e2f6f3f32d1e200',
    'MYC-ERK full': 'dc5c4d1012360f3e71a99d926aead01a24c81c91a9fe0a9efc670cd13e353a12',
    'MYC-ERK half': 'b60f81e659b0bbb68995d825f5108a8416cacc475faf04c478eb9e6c39d58816',
    'MYC-ERK adaptive': 'a57faaca86899d4749aa25765e98e6acd88cdc1a0bf5bd4ce254ae93d8bb1cb4',
    'palbociclib shrunk': '9f79dd13b6a1413ad6328041c393de648415830e20c3d8901e54ba89bf4ac384',
    'palbociclib full': '52509eb4742a4013623549a718d430a87b35f2ef28c83fa51c1af4c4ad91b406',
}


def funding_inputs(sbml, ledger, *, reference_sbml=None, expanded=False):
    """Verify the declared reference chains, native reactions and metabolic starting stocks."""
    prior = ledger['models']['myc_only']
    parent = sbml if reference_sbml is None else reference_sbml
    laws = audit_laws(parent)
    if (sha256(parent.encode()).hexdigest() != prior['sbml_sha256'] or laws != ledger['translation_reactions']
            or not np.array_equal(TIMES/60,ledger['minutes']) or ledger['dose_nM'] != 1.56):
        raise ValueError('Independent birth ledger does not match the signaling scenario')
    if reference_sbml is not None:
        from vhcell.rna_regulation_profiles import PROFILE_DIGESTS
        variant_sha = sha256(sbml.encode()).hexdigest()
        if audit_laws(sbml) != laws or variant_sha not in {*PROFILE_DIGESTS.values(), *KINASE_RESPONSE_MODELS.values(), PROTECTED_SHA}:
            raise ValueError('Research profile must preserve the verified translation laws and model identity')
    references = {g:ledger['references'][g][REFERENCE_IDS[g][0]] for g in GENES}
    lengths = {g:r['residues'] for g,r in references.items()}
    if any(not r['identical_MANE_Select_RefSeq_Ensembl'] or chain_cost(lengths[g]) != r['per_chain']
           for g,r in references.items()):
        raise ValueError('A verified MANE reference is required')
    if expanded:
        extra = audit_laws(sbml, EXTRA_REACTIONS)
        if reference_sbml is not None:
            expected = audit_laws(parent, EXTRA_REACTIONS)
            if variant_sha == PROTECTED_SHA:
                # The frozen variant changes only EIF4EBP1 kappa among the nine funded chains.
                target = expected['EIF4EBP1']['kappa'] * SCALES['EIF4EBP1_birth']
                if not isclose(extra['EIF4EBP1']['kappa'], target, rel_tol=1e-14):
                    raise ValueError('Protected EIF4EBP1 birth capacity does not match the frozen basal scale')
                expected['EIF4EBP1']['kappa'] = extra['EIF4EBP1']['kappa']
            if extra != expected:
                raise ValueError('Research profile changed an unregistered funded gene-specific translation law')
        laws.update(extra)
        references.update(extra_chain_references())
        lengths.update({g:references[g]['residues'] for g in extra})
    with np.load(ROOT/energy.RAW, allow_pickle=False) as raw:
        initial_states = {g:raw[parameters[3]+'_baseline_states'][:,-1].copy() for g,parameters in energy.PRECISIONS.items()}
    if any(np.any(v[27:] != 0) for v in initial_states.values()):
        raise ValueError('Pre-equilibrated reference baseline requires zero initial auxiliary coordinates')
    return laws, references, lengths, initial_states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    ledger, ledger_digest = load_reference_ledger()
    if sha256((ROOT/energy.RAW).read_bytes()).hexdigest() != energy.PINS[energy.RAW]:
        raise ValueError('Finite baseline archive changed')
    reduction.validate_reduction(core)
    fits = ROOT/'results'
    dusp6 = json.loads((fits/'dusp6_memory_candidate.json').read_text())
    source = (ROOT/'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml').read_text()
    parent = build_feedback_sbml(source,Dusp6Memory(**dusp6['parameters']))
    sbml, _ = apply_expression_revision(parent,'myc_only', fits)
    prior = ledger['models']['myc_only']
    laws, references, lengths, initial_states = funding_inputs(sbml, ledger)
    output = dict(signaling_profile='myc_only on DUSP6-feedback background', signaling_sbml_sha256=prior['sbml_sha256'],
                  source_states=prior['native_solver_states'], source_cell_volume_L=laws['FOS']['source_volume_L'],
                  baseline_sha256=energy.PINS[energy.RAW], passive_ledger_sha256=ledger_digest,
                  minutes=(TIMES/60).tolist(), names=NAMES, units=['M']*28+['mol']*3, MANE_Select=references, arms={},
                  scope='Fixed one-way translation forcing. Finite glycolysis with original NTP/NDP proxy and inert PPi.')
    rhs = ConcentrationRHS(sbml,{l:0. for l in LIGANDS})
    jacobian = BoundedSparseJacobian(rhs)
    for arm, dose in [('vehicle',0.),('EGF',1.56)]:
        initial = rhs.initial_state.copy()
        initial[rhs.species.index('E')] = dose
        output['arms'][arm] = {'dose_nM':dose,'loads':{}}
        for grade in ('standard','tight'):
            source_rtol = energy.PRECISIONS[grade][0]
            signal = solve_ivp(rhs,(0.,TIMES[-1]),initial,method='BDF',jac=jacobian,dense_output=True,
                               rtol=source_rtol,atol=1e-12)
            if not signal.success or signal.t[-1] != TIMES[-1]:
                raise ValueError('Failed live signaling integration')
            signal_sample = signal.sol(TIMES)
            if grade == 'standard':
                coarse_signal, coarse_states = signal_sample, {}
            else:
                src_error = energy.scaled(np,coarse_signal,signal_sample,1e-9)
                if src_error > 1:
                    raise ValueError(f'Unresolved source-state precision: {src_error}')
                output['arms'][arm]['max_scaled_signal_error'] = src_error
            for label, three in [('DUSP6_only',False),('three_genes',True)]:
                states, stats = funding_simulation(signal, rhs.species, laws, lengths, initial_states[grade], grade, three)
                expected = prior['arms'][arm]['gross_chain_birth_mol']
                meter_error = {}
                for j,g in enumerate(GENES):
                    meter = states[28+j]
                    if g == 'DUSP6' or three:
                        target = np.asarray(expected[g])
                        delta = float(np.max(np.abs(meter[1:]/target[1:] - 1.)))
                        if delta > 1e-5 or meter[0] != 0. or np.any(np.diff(meter) <= 0.):
                            raise ValueError(f'Birth ledger reconciliation failed for {g}: {delta}')
                        meter_error[g] = delta
                    elif np.any(meter != 0.):
                        raise ValueError(f'Omitted birth load counted: {g}')
                stats['max_relative_meter_error_vs_independent_ledger'] = meter_error
                charged = sum(lengths[g]*np.asarray(expected[g]) for g in (GENES if three else ('DUSP6',)))
                ppi_mol = states[NAMES.index('PPi_accounting')]*output['source_cell_volume_L']
                ppi_error = float(np.max(np.abs(ppi_mol[1:]/charged[1:] - 1.)))
                if ppi_error > 1e-5:
                    raise ValueError(f'Accumulated PPi disagrees with independent ATP charging: {ppi_error}')
                stats['max_relative_PPi_mol_error_vs_ledger_charging'] = ppi_error
                entry = output['arms'][arm]['loads'].setdefault(label,{})
                entry[grade+'_diagnostics'] = stats
                if grade == 'standard':
                    coarse_states[label] = states
                else:
                    state_error = energy.scaled(np,coarse_states[label][:28], states[:28],1e-10)
                    aux_error = energy.scaled(np,coarse_states[label][28:],states[28:],1e-26)
                    if max(state_error,aux_error) > 1:
                        raise ValueError(f'Unresolved finite-state precision: {state_error}, {aux_error}')
                    entry.update(max_scaled_metabolic_stock_error=state_error, max_scaled_meter_error=aux_error,
                                 tight_states=states.tolist())
        print(arm, 'validated', flush=True)
    contrasts = {}
    for n in ('ATP','ADP','AMP','NTP','NDP','Phosphate','PPi_accounting','Lactate','Lactate_media'):
        index = NAMES.index(n)
        extra = {arm:np.asarray(row['loads']['three_genes']['tight_states'][index]) -
                 row['loads']['DUSP6_only']['tight_states'][index] for arm,row in output['arms'].items()}
        contrasts[n] = {arm+'_extra_load_M': x.tolist() for arm,x in extra.items()}
        contrasts[n]['EGF_minus_vehicle_extra_load_M'] = (extra['EGF']-extra['vehicle']).tolist()
    output['stock_contrasts'] = contrasts
    with args.out.open('x') as f:
        json.dump(output,f,allow_nan=False,separators=(',',':'))
        f.write('\n')


if __name__ == '__main__':
    main()
