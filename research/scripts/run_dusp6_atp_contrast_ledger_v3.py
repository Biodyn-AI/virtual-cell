"""Source-integrated net ATP contrast ledgers; independent replay is grid-only."""

import hashlib
import io
import json
import math
import os
import resource
import runpy
import shutil
import signal
import stat
import time
from types import SimpleNamespace
from pathlib import Path


ROOT=Path(__file__).resolve().parents[1]
PHASE='dusp6_atp_contrast_ledger_v3'
SELF='scripts/run_dusp6_atp_contrast_ledger_v3.py'
AUTHOR_FILES=(SELF,'tests/test_dusp6_atp_contrast_ledger_v3.py','docs/DUSP6_ATP_CONTRAST_LEDGER_V3_PLAN.md')
SAVED_PRODUCER='code_history/review_dusp6_atp_contrast_ledger_saved_v3.py'
SAVED_TEST='tests/test_dusp6_atp_contrast_ledger_saved_review_v3.py'
SAVED_REVIEW='results/dusp6_atp_contrast_ledger_saved_review_v3.json'
ROOT_PRODUCER='code_history/review_dusp6_atp_contrast_ledger_root_v3.py'
DRAFT='models/dusp6_atp_contrast_ledger_draft_v3.json'
FINAL='models/dusp6_atp_contrast_ledger_v3.json'
PEER_REVIEW='results/dusp6_atp_contrast_ledger_prelaunch_v3.json'
ROOT_REVIEW='results/dusp6_atp_contrast_ledger_root_v3.json'
RAW='runs/dusp6_atp_contrast_ledger_v3/raw.npz'
RESULT='results/dusp6_atp_contrast_ledger_v3.json'
FINDINGS='docs/DUSP6_ATP_CONTRAST_LEDGER_V3_FINDINGS.md'
CLOSURE='results/dusp6_atp_contrast_ledger_preservation_v3.json'
LOG='runs/dusp6_atp_contrast_ledger_v3.log'
EXIT='runs/dusp6_atp_contrast_ledger_v3_exit.json'
PHASE_FILES=(*AUTHOR_FILES,SAVED_PRODUCER,SAVED_TEST,SAVED_REVIEW,ROOT_PRODUCER,DRAFT,FINAL,
    PEER_REVIEW,ROOT_REVIEW,RAW,RESULT,FINDINGS,CLOSURE,LOG,EXIT)
POLICY='results/resource_budget_phase_v135.json'
POLICY_SHA='6770ad5dd8bc0a8a3545b26bef6c95d27481127ae3719101a7ec4e60701ff1fb'
SOURCE_CASES=('no_EGF','no_EGF_tight','EGF_1nM','EGF_1nM_tight')
SOURCE_SECONDS=(0.,360.,720.,1800.,3600.,7200.,14400.,28800.,57600.,86400.)
ACCURACIES=('coarse','fine')
TARGET_VOLUME=5.25e-12
LEDGER_REACTIONS=('HK1','PFKP','PGK','PKM2','AK','NDPK','CK','ATPase')
LEDGER_COEFFICIENTS=(-1,-1,1,1,1,-1,-1,-1)
LEDGER_NAMES=tuple('delta_I_'+name+'_M' for name in LEDGER_REACTIONS)
INDEPENDENT_SCOPE='saved_grid_only'
INDIVIDUAL_CONTINUOUS_INTEGRALS_CERTIFIED=False
PARTITION={'author':122880,'independent_including_receipt':126976,'root':40960,'profiles':32768,
    'RAW':262144,'complete_result':131072,'findings':16384,'closure':8192,'log_exit':16384,'unassigned':290816}
LIMITS={'CPU_seconds':60,'work_wall_seconds':70,'whole_wall_seconds':90,'RSS_bytes':402653184,
    'CPU_affinity':[0],'core_limit':0,'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944}
TOLERANCES={'coarse':{'rtol':1e-10,'atol_M':1e-13},'fine':{'rtol':1e-12,'atol_M':1e-15}}
EXECUTION_ORDER=('coarse_baseline','coarse_zero','fine_baseline','fine_zero',
    *(accuracy+'_'+case for accuracy in ACCURACIES for case in SOURCE_CASES))

PARENT_HELPER='scripts/run_dusp6_continuous_metabolism_v1.py'
PARENT_READER='code_history/review_dusp6_continuous_metabolism_saved_v1.py'
CORE='src/vhcell/glycolysis_minute_reference_v1.py'
HELPER='scripts/run_glycolysis_minute_reference_v1.py'
FORCING='src/vhcell/projected_birth_forcing.py'
SOURCE_PUBLIC=('models/native_dusp6_dense_source_saved_v1d.json', 'results/native_dusp6_dense_source_saved_review_v1d.json', 'runs/native_dusp6_dense_source_saved_v1d_exit.json', 'results/native_dusp6_dense_source_saved_preservation_v1d.json', 'results/native_dusp6_dense_source_v1.json', 'models/native_dusp6_dense_source_v1.json', 'results/native_dusp6_dense_source_preservation_v1.json')
PARENT_PUBLIC=('models/dusp6_continuous_metabolism_v1.json', 'results/dusp6_continuous_metabolism_v1.json', 'results/dusp6_continuous_metabolism_saved_review_v1.json', 'runs/dusp6_continuous_metabolism_v1_exit.json', 'results/dusp6_continuous_metabolism_preservation_v1.json')
FIXED_PINS={'results/resource_budget_phase_v135.json': '6770ad5dd8bc0a8a3545b26bef6c95d27481127ae3719101a7ec4e60701ff1fb',
 'src/vhcell/glycolysis_minute_reference_v1.py': 'a133f2634ddd0eb241efc542b1d20b9879189f399f9273f9499e7a3922652653',
 'scripts/run_glycolysis_minute_reference_v1.py': 'c55c71c59e61746f959bd4203ee724168d1e7dda82e0d465862f6ab5e2c9ee9a',
 'scripts/run_dusp6_signal_demand_replay_v1.py': 'e3a3c7a5938a812377da7f20b5957c0d33294b73f841ea1c0d3f067ad63424fa',
 'src/vhcell/projected_birth_forcing.py': '019477f18eb20b6ca8ce1025f23cad06ec326cafb5fd408cf9b29fef6ff69afb',
 'src/vhcell/biosynthesis.py': 'b2b2b0fb1cab21fd2621cb0aec9994aea62a806641e6b97ac891ed49e3363664',
 'models/four_gene_resources_v1.json': '828d34e2f994a63d310d11943ebdcda889c2839c5b12f49da76097b292a3dcb1',
 'results/first_coupling_trna_producers.json': '9ee48d04df302112c725c371950883b09c78987d07c45b4385c9086004ad028f',
 'results/pten_pool_audit_v1.json': 'a905d90bdc80ed25274727b51cb192bdeb24b952a611adbdd9edd5398692b691',
 'results/ampk_cpu_runtime_metadata_v2.json': 'f33af6b28dff43ad82930053eeed04459180a6ecd7216f9857a2f54ace176e67',
 'results/ampk_cpu_runtime_solver_overlay_v1.json': '7863f5cbe721811bcbbf10f981acb7f3a2b774cc0f60de52529b75726208ff9c',
 'requirements.lock.txt': '094803b638d67ff6f87d61eaf86d5785fd2d35d2582f1fbd7aa300145a355f14',
 'scripts/run_python.py': 'a312ad7d1c7007674ed77b3566881ad4ece5d87fc52a43ceec45ea78bc037372',
 'code_history/review_glycolysis_minute_saved_v1.py': '5650556b303fabd9088208899f9576bff2de70d6638174b1606c4e6f21d214c7',
 'code_history/review_pten_amount_impulse_saved_v1.py': '083a06e37b96c3179d2ff937d52ced95905846de20456e24b16ac8331e398890',
 'data/glycolysis_v0_7_6/src/enzyme_rates.jl': '743581f2836471986243a81cfeaea5a40642d7a872106da2375b96399df4996b',
 'data/glycolysis_v0_7_6/src/model_parameters.jl': '1bb7ed565d75ab026b03b359b9b09ef19259bdf0d07f1dad4d3ac100e962546c',
 'data/glycolysis_v0_7_6/src/ODEs.jl': '0379437469a3bdd9dcf2a676bba9c0ad592627c8df89bdccea9206574147fc3c',
 'scripts/run_dusp6_continuous_metabolism_v1.py': 'c7c4c8a502bd00687ab57230053f537ac80fab02f15849db584d47fc7d90ff28',
 'code_history/review_dusp6_continuous_metabolism_saved_v1.py': 'd1bed5ad81e81efa68ade475c6033fd71a06b7fe78c7e8cb9da97ca13c064c91',
 'models/native_dusp6_dense_source_saved_v1d.json': '7c0bfdc72c96299640f6b05f60e76ce1dbe82ad9072989933fdb6574f2498a17',
 'results/native_dusp6_dense_source_saved_review_v1d.json': 'e546ed7463520d29460f46d1902535480aee218a4e0451175181c95da84897da',
 'runs/native_dusp6_dense_source_saved_v1d_exit.json': 'a26cb9b4cacf7213cc4d1a8dfbee5df46b1761fc9ce880d6db0519be682495cb',
 'results/native_dusp6_dense_source_saved_preservation_v1d.json': '20c0d7d0677a0a50c5a84541a2e003f5893b04e8d32d5e6cdd2fcbf4df0529b8',
 'results/native_dusp6_dense_source_v1.json': 'e29e139133aef0e04de1967ca2774344232efa5feb32dbf13a6150c81687067f',
 'models/native_dusp6_dense_source_v1.json': '8f80ee5a65d983582267f78d092259f73b2c0fbfa6550bb7be329dacc8979342',
 'results/native_dusp6_dense_source_preservation_v1.json': '7241b20785ee1b2e64b5407730765e5219a419ffc4440c0dd852bd071d3294f5',
 'models/dusp6_continuous_metabolism_v1.json': '28f2d803469beac0099c55a04ab47022b7b28454e9121fb4ca3b82140f5d62db',
 'results/dusp6_continuous_metabolism_v1.json': 'bcfb1a186c8e5f793c4e6d15f9a20e499d94c4c49769b583f1916ba6b56ec812',
 'results/dusp6_continuous_metabolism_saved_review_v1.json': '5310661500d33676a7763b1105c5e7c05d6720dbc5ad3f3b5ce77ab443e40a9e',
 'runs/dusp6_continuous_metabolism_v1_exit.json': 'a1ff0f75e4cb861b254cfc74f0f6c78c9670aba9f0c11de19f48171a87aaf6e5',
 'results/dusp6_continuous_metabolism_preservation_v1.json': 'daa7f5cc9e88ef1a0ec5b2b6e3b26487efa54e43b46ea0ee0000bba30b1354de'}
FIXED_PINS[ROOT_PRODUCER]='a9f16fc1469d98221f17a1cbf45724ee0e191c3e43aa564000feb931a2277fe6'
FAILED_V1_PUBLIC=('models/dusp6_atp_contrast_ledger_v1.json','results/dusp6_atp_contrast_ledger_v1.json',
    'results/dusp6_atp_contrast_ledger_saved_review_v1.json','results/dusp6_atp_contrast_ledger_preservation_v1.json')
FIXED_PINS.update(dict(zip(FAILED_V1_PUBLIC,('0e75e733ed2cbc21adcc2ae467eef8b1a49d234a7b7b06c121011a3f921d3ab6',
    '1bc600bcf585199951b7012a5b64aa43f569c36678a9c816533443c1815e3f32',
    'ef85212bd4ce76bd5108f3d044d82ec81f6a74520b9abcacc013412d25fa0f89',
    'b58924332a107899bf7d299430c8ce5922a08983c9c65c67f8f42c8cca94d0df'))))
FAILED_V2_PUBLIC=('models/dusp6_atp_contrast_ledger_v2.json','results/dusp6_atp_contrast_ledger_v2.json',
    'results/dusp6_atp_contrast_ledger_saved_review_v2.json','results/dusp6_atp_contrast_ledger_preservation_v2.json')
FIXED_PINS.update(dict(zip(FAILED_V2_PUBLIC,('88c4ebf7be41e40219210d089d6f3a2a73cb62c12649cbed042bc10846dc9383',
    '8f122a52e07e25aadf70afdc8c29a816bb423005ca6b2d58b46278fcc74b8f99',
    'a477251d22347d84de469fe07263fab60cf7e72b4262ae4bbc3147e976706b64',
    '5d7b97d502ae041d353845acfc3f54d2c4a38e5603c0c44720cb61f03fea8001'))))
INPUTS=(*FIXED_PINS,*AUTHOR_FILES,SAVED_PRODUCER,SAVED_TEST)
PARENT_RAW={'path':'runs/dusp6_continuous_metabolism_v1/raw.npz','bytes':47869,'mode':384,
    'sha256':'0f7b48a57b021f44e6aea810027a6d127bc13fb1fa915d7acee85ae35914d682'}
CONSTANT_CORE_COORDINATES=('Glucose_media','Lactate_media','F26BP','Citrate','Phenylalanine')
INTERNAL_STATE_COUNTS={'control':24,'loaded':56}
REDUCTION={'method':'exact_constant_coordinate_elimination','coordinates':list(CONSTANT_CORE_COORDINATES),
    'auxiliary_coordinates_eliminated':0,'internal_state_counts':INTERNAL_STATE_COUNTS,
    'constant_values':'own_branch_initial_binary64_bits','active_order':'original_order_minus_named_clamps',
    'omitted_derivative_required':'numeric_zero_at_every_RHS_query','dynamic_trial_clipping':False,
    'publication':'full29_or66_before_domain_and_success_checks','active_returned_bits_preserved':True}
EXTERNAL_ZERO_INTERPOLATION_USED=False
PROTOCOL={'method':'BDF','first_step_minutes':1e-8,'baseline_minutes':100.,'baseline_points':20,
    'source_times_seconds':list(SOURCE_SECONDS),'metabolic_times_minutes':[value/60. for value in SOURCE_SECONDS],
    'solves':12,'complete_records':140,'reduction':REDUCTION,'initial_states':29,'control_states':29,'loaded_states':66,'rates':17,
    'loaded_block_ranges':{'loaded':[0,29],'paired_zero':[29,58],'ledgers':[58,66]},
    'execution_order':list(EXECUTION_ORDER),'tolerances':TOLERANCES,'meter_atol_mol':1e-32,
    'ledger_atol_M':{'coarse':1e-13,'fine':1e-15},'legacy_carry':'two_first29_binary64_bit_copies',
    'branch_ledger_reset':'eight_positive_binary64_zeros','core_domain':'unchanged_strict_nonnegative27_each_block',
    'returned_biological_auxiliary_domain':'finite_nonnegative','internal_biological_auxiliary_domain':'finite_only_no_feedback',
    'ledger_domain':'finite_signed_no_feedback','contrast_reference':'jointly_integrated_paired_zero',
    'external_zero_interpolation_used':False,'negative_trial':'numerical_domain_abort_not_starvation'}
CRITERIA={'state_absolute_M':1e-10,'state_relative':1e-5,'rate_absolute_M_per_min':1e-9,'rate_relative':1e-4,
    'pool_absolute_M':1e-10,'pool_relative':1e-7,'meter_absolute_mol':1e-26,'meter_relative':1e-5,
    'meter_source_comparisons':['interval_increments','cumulative_left_fold_from_zero'],
    'parent_first28_and_meter_use_original_scales':True,'parent_rate_comparison':'descriptive_only',
    'ATP_contrast_balance_absolute_M':1e-12,'ledger_precision':'descriptive_only_no_amplitude_gate',
    'paired_zero_state_rate_pool_precision_uses_original_scales':True,
    'paired_zero_vs_standalone_first28_and_meter_uses_original_scales':True,
    'source_precision_comparisons':'separate_diagnostics_not_metabolic_precision_gate'}
RAW_BOUNDS={'maximum_bytes':262144,'complete_members':51,'recipe_bytes':65536,'source_request_bytes':16384,
    'per_NPY_bytes':131072,'total_expanded_bytes':172648}
HYPOTHESES={'source_amount_as_mol_per_reference_cell':True,'physical_source_clock_validated':False,
    'operational_seconds_to_minutes_factor':60,'constant_target_aqueous_volume_L':TARGET_VOLUME,
    'free_chemical_coordinate_mapping':True,'generic_NTP_NDP_as_GTP_GDP':True,'inert_PPi':True,
    'unchanged_background_ATPase_partition':True,'additional_demand_may_double_count_basal_ownership':True,
    'boundary_supply_and_gross_tRNA_availability_proven':False,'expression_feedback':False,
    'biological_completion_or_physiological_prediction':False,'gross_forward_reverse_attribution':False,
    'causal_regulation_or_free_energy_claimed':False}
CONTRAST='Net ATP flux CONTRAST versus own zero under additional one-way DUSP6 synthesis-equivalent demand'
PARENT_FUNCTIONS=('continuous_rhs','assess','load_core','static_core_names','shared_metadata','numerical_modules',
    'library_snapshot','module_origins','compile_recipe_source','source_graph','source_snapshot','make_source')
ASSESSMENT_FIELDS=('passed','metabolic_precision','state_max_scaled','rate_max_scaled','meter_precision_max_scaled',
    'four_pool_drift_max_scaled','extended_formal_P_drift_max_scaled','meter_vs_source_quad_max_scaled',
    'meter_cumulative_source_max_scaled','ATP_contrasts_vs_own_zero','source_precision_max_absolute_M',
    'source_precision_is_separate','parent_first28_max_scaled','parent_meter_max_scaled','parent_rate_max_scaled',
    'ATP_contrast_balance_max_absolute_M','ATP_ledger_diagnostics','source_precision','paired_zero_checks',
    'ATP_contrasts_vs_paired_zero','paired_zero_reference_drift')


def need(condition,code):
    if not condition:raise ValueError(code)


def encoded(value):
    return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def digest(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for body in iter(lambda:stream.read(1048576),b''):result.update(body)
    return result.hexdigest()


def held_functions(name,names):
    path=ROOT/name;need(path.resolve()==path and not path.is_symlink() and path.is_file()
        and digest(path)==FIXED_PINS[name],'HELD_CODE_PIN:'+name)
    namespace=runpy.run_path(str(path),run_name='held_readonly_contrast_ledger_helpers')
    need(digest(path)==FIXED_PINS[name],'HELD_CODE_CHANGED')
    return SimpleNamespace(**{key:namespace[key] for key in names})


def load_parent():return held_functions(PARENT_HELPER,PARENT_FUNCTIONS)


def contracts():
    parent=load_parent();names,rates=parent.static_core_names()
    return {'schema':PHASE+'_metadata_contract','protocol':PROTOCOL,'criteria':CRITERIA,'limits':LIMITS,
        'control_state_order':[*names,'PPi_accounting','cumulative_q_mol'],
        'state_order':[*names,'PPi_accounting','cumulative_q_mol',
            *['paired_zero__'+name for name in (*names,'PPi_accounting','cumulative_q_mol')],*LEDGER_NAMES],
        'state_rows_by_label':{label:state_rows(label) for label in segment_labels()},'initial_state_rows':29,
        'state_units':(['M']*28+['mol_per_reference_cell_hypothesis'])*2+['M']*8,'rate_order':list(rates),
        'ledger_reactions':list(LEDGER_REACTIONS),'ledger_ATP_coefficients':list(LEDGER_COEFFICIENTS),
        'hypotheses':HYPOTHESES,'contrast':CONTRAST,'target_volume_L_per_cell_hypothesis':TARGET_VOLUME,
        'reference_event':'DUSP6_protein','residues':381,'common_currency_vector':{'ATP':-381,'AMP':381,
            'PPi':381,'GTP':-760,'GDP':760,'Pi':760},'parent_reference':PARENT_RAW,
        'parent_public_graph':list(PARENT_PUBLIC),'native_source_public_graph':list(SOURCE_PUBLIC),'failed_V1_public_graph':list(FAILED_V1_PUBLIC),
        'failed_V2_public_graph':list(FAILED_V2_PUBLIC),'constant_core_coordinates':list(CONSTANT_CORE_COORDINATES),
        'internal_state_counts':INTERNAL_STATE_COUNTS,'reduction':REDUCTION,
        'native_curve_cases':list(SOURCE_CASES),'native_quadrature_scalars_opened':36,
        'parent_RAW_numeric_readset':['initial',*[label+'_'+field for label in segment_labels() for field in ('times','states','rates')]],
        'parent_q_or_document_values_opened':False,'raw_bounds':RAW_BOUNDS,'raw_names':list(raw_names()),
        'raw_complete_forecast':raw_forecast(),'phase_files':list(PHASE_FILES),'read_only_reuse':parent.shared_metadata(),
        'reused_functions':{'parent_source':list(PARENT_FUNCTIONS),'parent_reader':['read_owned_npz','numeric'],
            'journal_helper':['ArrayJournal'],'forcing':['DenseStep','PiecewiseProjection','native_birth_rate']},
        'assessment_fields':list(ASSESSMENT_FIELDS),'source_scope':'solver_integrated_contrast_ledgers',
        'independent_scope':INDEPENDENT_SCOPE,'individual_continuous_integrals_certified':False,
        'offgrid_zero_interpolation_certified':False,'external_zero_interpolation_used':False,
        'contrast_reference':'jointly_integrated_paired_zero','reference_drift_is_reaction_contribution':False,
        'reference_identity':'real arithmetic; no forced binary64 equality','old_main_or_resources_called':False,
        'held_globals_mutated':False,'new_HTTP_calls':0,'new_private_bytes':0,
        'new_private_bytes_scope':'outside_exact17_phase_paths',
        'actual_defaults_or_array_values_read_during_metadata':False}


def profile_contract():
    return {'schema':PHASE+'_plan','phase':PHASE,'maximum_code_bytes':1048576,
        'maximum_author_bytes':122880,'independent_saved_review_maximum_bytes':126976,'maximum_root_bytes':40960,
        'maximum_profiles_bytes':32768,'maximum_result_bytes':131072,'maximum_artifact_bytes':262144,
        'maximum_findings_bytes':16384,'maximum_closure_bytes':8192,'maximum_log_exit_bytes':16384,
        'metadata_contract_sha256':hashlib.sha256(encoded(contracts())).hexdigest(),
        'protocol':PROTOCOL,'criteria':CRITERIA,'hypotheses':HYPOTHESES,'contrast':CONTRAST,
        'source_request_definition':{'native_admission':SOURCE_PUBLIC[1],'accepted_metabolic_parent':PARENT_PUBLIC[2],
            'parent_RAW':PARENT_RAW,'no_sparse_interpolation':True,'new_native_or_LP_solves':0},
        'limits':LIMITS,'phase_files':list(PHASE_FILES)}


def segment_labels():
    return tuple(accuracy+'_'+case for accuracy in ACCURACIES for case in ('baseline','zero',*SOURCE_CASES))


def raw_names():
    return ('initial','shared_recipe','source_request',*(label+'_'+field for label in segment_labels()
        for field in ('times','states','rates','q')))


def state_rows(label):
    need(label in segment_labels(),'REGISTERED_SEGMENT_LABEL')
    return 29 if label.endswith(('_baseline','_zero')) else 66


def raw_forecast():
    payload=29*8+(60*29+80*66)*8+140*(8+17*8+8)+65536+16384
    return {'numeric_and_max_document_bytes':payload,'maximum_expanded_NPY_bytes':payload+51*256,
        'maximum_STORED_equivalent_ZIP_bytes':payload+51*512,'member_count':51,
        'compression_ratio_assumption':False}


def validate_ATP_row(core):
    names=tuple(core.STATE_NAMES);rates=tuple(core.RATE_NAMES)
    need(len(names)==len(set(names))==27 and len(rates)==len(set(rates))==17,'EXACT27_17_CORE_NAMES')
    row=tuple(core.STOICHIOMETRY[names.index('ATP')])
    expected={name:value for name,value in zip(LEDGER_REACTIONS,LEDGER_COEFFICIENTS)}
    need(len(row)==17 and all(type(value) is int and value==expected.get(name,0)
        for name,value in zip(rates,row)) and set(expected)<=set(rates),'EXACT_EIGHT_ATP_COEFFICIENTS')
    return LEDGER_COEFFICIENTS


def validate_reduction(core):
    names=tuple(core.STATE_NAMES);need(len(names)==len(set(names))==27,'REDUCTION_EXACT27_NAMES')
    need(set(CONSTANT_CORE_COORDINATES)<=set(names),'NAMED_FIVE_CONSTANT_COORDINATES')
    need(not set(CONSTANT_CORE_COORDINATES)&{'ATP','AMP','NTP','NDP','Phosphate'},'NO_CONSTANT_RECEIVES_FORCING')
    for name in CONSTANT_CORE_COORDINATES:
        row=core.STOICHIOMETRY[names.index(name)]
        need(len(row)==17 and all(type(value) is int and value==0 for value in row),'EXACT_ZERO_STOICHIOMETRIC_ROW:'+name)
    return {'coordinates':list(CONSTANT_CORE_COORDINATES),'zero_rows_verified':True,'no_forcing_verified':True,
        'auxiliary_coordinates_eliminated':0}


def reduction_indices(names,rows):
    need(len(names)==len(set(names))==27 and set(CONSTANT_CORE_COORDINATES)<=set(names)
        and rows in (29,66),'REDUCTION_LAYOUT')
    base={names.index(name) for name in CONSTANT_CORE_COORDINATES}
    omitted=tuple(index for index in range(rows) if index in base or (rows==66 and index-29 in base))
    active=tuple(index for index in range(rows) if index not in omitted)
    need(len(active)==(24 if rows==29 else 56),'REDUCTION_INTERNAL_DIMENSION')
    return active,omitted


def expand_state(np,reduced,template,active):
    reduced=np.asarray(reduced);template=np.asarray(template)
    need(template.ndim==1 and template.size in (29,66) and template.dtype==np.dtype('float64')
        and reduced.dtype==np.dtype('float64') and reduced.ndim in (1,2)
        and reduced.shape[0]==len(active) and tuple(sorted(set(active)))==tuple(active)
        and all(type(index) is int and 0<=index<template.size for index in active),'EXPAND_REGISTERED_FLOAT_LAYOUT')
    # Assignment copies the returned active binary64 bits, including signed
    # zero and nonfinite rejected prefixes. No dynamic value is projected.
    full=template.copy() if reduced.ndim==1 else np.repeat(template[:,None],reduced.shape[1],axis=1)
    full[list(active)]=reduced
    return full


def make_reduced_rhs(np,full_rhs,template,active,omitted,context,label,names):
    need(set(active).isdisjoint(omitted) and set(active)|set(omitted)==set(range(len(template))),
        'COMPLETE_REDUCTION_PARTITION')
    def derivative(time,reduced):
        full=expand_state(np,reduced,template,active)
        try:
            answer=np.asarray(full_rhs(time,full),dtype=np.float64)
            need(answer.shape==template.shape and np.isfinite(answer).all(),'FINITE_FULL_REDUCTION_DERIVATIVE')
            need((answer[list(omitted)]==0).all(),'OMITTED_DERIVATIVES_NUMERIC_ZERO')
            return answer[list(active)].copy()
        except Exception as error:
            if not context.get('first_domain_failure'):
                details={'segment':label,'time_minutes_hex':float(time).hex(),
                    'block':'unclassified','coordinate':None,'value_hex':None,'exception_type':type(error).__name__[:40]}
                for block,start in (('loaded',0),('paired_zero',29)) if len(template)==66 else (('control',0),):
                    for offset,name in enumerate(names):
                        value=float(full[start+offset])
                        if not math.isfinite(value) or value<0:
                            details.update(block=block,coordinate=name,value_hex=value.hex());break
                    if details['coordinate'] is not None:break
                context['first_domain_failure']=details
            raise
    return derivative


def make_rhs(core,parameters,loaded_rhs,zero_rhs=None):
    """Evaluate both unchanged29 laws at this callback state/time.

    No external zero interpolant is queried. Eight signed finite auxiliaries
    integrate net flux differences and never feed back into either block.
    """
    coefficients=validate_ATP_row(core)
    def derivative(time,values):
        rows=29 if zero_rhs is None else 66
        need(getattr(values,'shape',None)==(rows,) and str(getattr(values,'dtype',None))=='float64'
            and all(math.isfinite(float(value)) for value in values),'FINITE_REGISTERED_COORDINATES')
        loaded=loaded_rhs(time,values[:29])
        need(len(loaded)==29 and all(math.isfinite(float(value)) for value in loaded),'LOADED29_DERIVATIVE')
        if zero_rhs is None:return loaded
        paired=zero_rhs(time,values[29:58])
        need(len(paired)==29 and all(math.isfinite(float(value)) for value in paired),'PAIRED_ZERO29_DERIVATIVE')
        current=core.rates(dict(zip(core.STATE_NAMES,map(float,values[:27]))),parameters)
        zero=core.rates(dict(zip(core.STATE_NAMES,map(float,values[29:56]))),parameters)
        contrast=[coefficient*(float(current[name])-float(zero[name]))
            for name,coefficient in zip(LEDGER_REACTIONS,coefficients)]
        need(all(math.isfinite(value) for value in contrast),'FINITE_SIGNED_CONTRAST_DERIVATIVE')
        return [*loaded,*paired,*contrast]
    return derivative


def scaled_error(np,left,right,absolute,relative):
    left=np.asarray(left);right=np.asarray(right)
    need(left.shape==right.shape and np.isfinite(left).all() and np.isfinite(right).all(),'COMPARISON_DOMAIN')
    return float(np.max(np.abs(left-right)/(absolute+relative*np.maximum(np.abs(left),np.abs(right)))))





def balance_residuals(ATP_loaded,ATP_zero,ledgers,meter,volume):
    need(type(volume) is float and math.isfinite(volume) and volume>0,'TARGET_VOLUME')
    need(len(ATP_loaded)==len(ATP_zero)==len(meter) and len(ledgers)==8
        and all(len(row)==len(meter) for row in ledgers),'BALANCE_ARRAY_SHAPES')
    answer=[]
    for index in range(len(meter)):
        terms=[float(ATP_loaded[index]),-float(ATP_zero[index]),
            *[-float(row[index]) for row in ledgers],381.*float(meter[index])/volume]
        need(all(math.isfinite(value) for value in terms),'FINITE_FLAT_BALANCE')
        answer.append(math.fsum(terms))
    return answer


def solve_segment(np,solve,core,parameters,rhs,initial,label,grid,tolerance,curve,journal,records):
    rows=state_rows(label);record={'label':label,'solver_returned':False,'rate_columns':0,'q_columns':0}
    records.append(record)
    validate_reduction(core);active,omitted=reduction_indices(tuple(core.STATE_NAMES),rows)
    template=np.asarray(initial,dtype=np.float64).copy()
    reduced_rhs=make_reduced_rhs(np,rhs,template,active,omitted,record,label,tuple(core.STATE_NAMES))
    reduced_tolerance=dict(tolerance,atol=np.asarray(tolerance['atol'])[list(active)].copy())
    result=solve(reduced_rhs,(0.,float(grid[-1])),template[list(active)].copy(),
        method='BDF',first_step=1e-8,t_eval=grid,dense_output=False,**reduced_tolerance)
    returned=np.asarray(result.y);record['internal_state_shape']=list(returned.shape)
    try:lifted=expand_state(np,returned,template,active)
    except Exception:
        # An unexpandable malformed return is an opaque failed prefix, never
        # described as full29/66. Closure still preserves its exact bytes.
        journal.append({label+'_times':np.asarray(result.t),label+'_states':returned})
        record.update(solver_returned=True,state_shape=list(returned.shape),state_representation='unexpanded_invalid_reduced_return')
        raise
    result.y=lifted;record['state_representation']='full_exact_constant_expansion'
    record.update(solver_returned=True,solver={'success':bool(result.success),'message':str(result.message)[:240],
        'nfev':int(result.nfev),'njev':int(result.njev),'nlu':int(result.nlu)})
    # All exposed state/time returns precede observation/domain/success checks.
    journal.append({label+'_times':np.asarray(result.t),label+'_states':np.asarray(result.y)})
    values=np.asarray(result.y);times=np.asarray(result.t);rates=[];qs=[];failures=[]
    if values.ndim==2 and values.shape[0]==rows:
        for column in values.T:
            try:
                observed=core.rates(dict(zip(core.STATE_NAMES,map(float,column[:27]))),parameters)
                rates.append([observed[name] for name in core.RATE_NAMES])
            except Exception as error:failures.append(error);break
    else:failures.append(ValueError('RETURNED_REGISTERED_STATE_SHAPE'))
    if times.ndim==1:
        for time in times:
            try:
                value=curve(float(time)*60.)
                need(type(value) is float and math.isfinite(value) and value>=0,'FINITE_SOURCE_Q');qs.append(value)
            except Exception as error:failures.append(error);break
    else:failures.append(ValueError('RETURNED_TIME_SHAPE'))
    journal.append({label+'_rates':np.asarray(rates,dtype=np.float64).T if rates else np.empty((17,0)),
        label+'_q':np.asarray(qs,dtype=np.float64).reshape(1,-1)})
    record.update(state_shape=list(values.shape),rate_columns=len(rates),q_columns=len(qs),dense_output_retained_in_RAM=False)
    if failures:raise failures[0]
    need(result.success and values.dtype==np.dtype('float64') and values.shape==(rows,len(grid))
        and times.dtype==np.dtype('float64') and np.array_equal(times,grid) and np.isfinite(values).all()
        and (values[:29]>=0).all() and (rows==29 or (values[29:58]>=0).all()),'SOLVER_OR_RETURNED_DOMAIN:'+label)
    need(np.array_equal(values[:,0].view(np.uint64),np.asarray(initial,dtype=np.float64).view(np.uint64)),
        'EXACT_INITIAL_BITS:'+label)
    need(len(rates)==len(qs)==len(grid) and np.isfinite(rates).all(),'COMPLETE_RETURNED_OBSERVATIONS')
    if rows==66:need((values[56:58]==0).all(),'PAIRED_ZERO_AUXILIARIES_NUMERIC_ZERO')
    for column,q in zip(values.T,qs):
        if q>0:need(column[core.STATE_NAMES.index('ATP')]>0 and column[core.STATE_NAMES.index('NTP')]>0,
            'UNSUPPORTED_FUNDED_RETURNED_STATE')
    result.observed_rates=np.asarray(rates,dtype=np.float64).T;result.observed_q=np.asarray(qs,dtype=np.float64)
    return result


def execute(np,solve,core,journal,record,source,*,volume,legacy_factory):
    record['reduction_proof']=validate_reduction(core);validate_ATP_row(core);parameters=core.nominal_parameters();record['nominal_parameters']=parameters
    native=core.nominal_initial_state()
    initial=np.asarray([native[name] for name in core.STATE_NAMES]+[0.,0.],dtype=np.float64)
    journal.append({'initial':initial});traces={};carries={};zero=lambda time:0.
    for accuracy in ACCURACIES:
        item=TOLERANCES[accuracy];atol=[item['atol_M']]*28+[1e-32]
        tolerance={'rtol':item['rtol'],'atol':np.asarray(atol)}
        base=legacy_factory(core,parameters,zero,volume=volume);rhs=make_rhs(core,parameters,base)
        grid=np.r_[0.,np.geomspace(1e-5,100.,19)];label=accuracy+'_baseline'
        baseline=solve_segment(np,solve,core,parameters,rhs,initial,label,grid,tolerance,zero,journal,record['segments'])
        traces[label]=baseline;carry=baseline.y[:,-1].copy()
        need(carry[27]==carry[28]==0.,'ZERO_BASELINE_AUXILIARIES');carries[accuracy]=carry
        label=accuracy+'_zero'
        traces[label]=solve_segment(np,solve,core,parameters,rhs,carry,label,np.asarray(SOURCE_SECONDS)/60.,
            tolerance,zero,journal,record['segments'])
    for accuracy in ACCURACIES:
        item=TOLERANCES[accuracy];block_atol=[item['atol_M']]*28+[1e-32]
        tolerance={'rtol':item['rtol'],'atol':np.asarray(block_atol+block_atol+[item['atol_M']]*8)}
        zero_rhs=legacy_factory(core,parameters,zero,volume=volume)
        for case in SOURCE_CASES:
            curve=source.curves[case];loaded_rhs=legacy_factory(core,parameters,curve,volume=volume)
            rhs=make_rhs(core,parameters,loaded_rhs,zero_rhs);label=accuracy+'_'+case
            start=np.concatenate((carries[accuracy].copy(),carries[accuracy].copy(),np.zeros(8,dtype=np.float64)))
            traces[label]=solve_segment(np,solve,core,parameters,rhs,start,label,np.asarray(SOURCE_SECONDS)/60.,
                tolerance,curve,journal,record['segments'])
    need(tuple(row['label'] for row in record['segments'])==EXECUTION_ORDER,'EXACT12_SOLVE_ORDER')
    return traces,initial,parameters


def strict_json(body):
    def pairs(rows):
        result={}
        for key,value in rows:need(key not in result,'DUPLICATE_JSON_KEY');result[key]=value
        return result
    return json.loads(body,object_pairs_hook=pairs,
        parse_constant=lambda value:(_ for _ in ()).throw(ValueError('NONFINITE_JSON')))


def identity(name,maximum=1048576):
    need(type(name) is str and not Path(name).is_absolute() and '..' not in Path(name).parts,'PROJECT_RELATIVE_PATH')
    path=ROOT/name;item=path.lstat()
    need(path.resolve()==path and stat.S_ISREG(item.st_mode) and item.st_nlink==1
        and item.st_uid==os.getuid() and item.st_size<=maximum,'REGULAR_BOUNDED_IDENTITY')
    checksum=digest(path);after=path.lstat()
    need((item.st_dev,item.st_ino,item.st_size,item.st_mtime_ns,item.st_mode)==
        (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_mode),'IDENTITY_CHANGED_DURING_HASH')
    return {'bytes':item.st_size,'sha256':checksum,'mode':stat.S_IMODE(item.st_mode)}


def read(name):
    path=ROOT/name;item=path.lstat()
    need(path.resolve()==path and stat.S_ISREG(item.st_mode) and item.st_nlink==1
        and 0<item.st_size<=1048576,'BOUNDED_PUBLIC_JSON_BEFORE_READ')
    return strict_json(path.read_bytes())


def public_identity(name,checksum):
    need(identity(name)['sha256']==checksum,'PUBLIC_INPUT_SHA:'+name)


def require_plan(plan,frozen=True):
    need(type(plan) is dict and plan.get('status')==('FROZEN' if frozen else 'DRAFT')
        and set(plan.get('input_sha256',{}))==set(INPUTS),'EXACT_PLAN_INPUTS')
    need(all(encoded(plan.get(key))==encoded(value) for key,value in profile_contract().items()),'PROFILE_CONTRACT')
    need(all(plan['input_sha256'].get(name)==checksum for name,checksum in FIXED_PINS.items()),'FIXED_PINS')
    need(set(plan.get('approval_sha256',{}))==({ROOT_REVIEW,PEER_REVIEW} if frozen else set()),'APPROVAL_SET')


def verify_approvals(plan,plan_sha,peer_sha):
    require_plan(plan,True)
    need(identity(FINAL)['sha256']==plan_sha and plan['approval_sha256'][PEER_REVIEW]==peer_sha,'FINAL_PROTOCOL_PEER')
    for name,checksum in plan['approval_sha256'].items():public_identity(name,checksum)
    draft,peer,root=read(DRAFT),read(PEER_REVIEW),read(ROOT_REVIEW)
    need(peer['passed'] is root['passed'] is True and peer['draft_sha256']==root['draft_sha256']==identity(DRAFT)['sha256']
        and peer['metadata_contract_sha256']==root['metadata_contract_sha256']==plan['metadata_contract_sha256']
        and root['peer_sha256']==peer_sha and root['producer_sha256']==plan['input_sha256'][ROOT_PRODUCER],
        'ACYCLIC_APPROVALS')
    need(encoded(plan)==encoded(dict(draft,status='FROZEN',approval_sha256=plan['approval_sha256'])),
        'ONLY_STATUS_APPROVAL_FREEZE')


def authenticate(plan,libraries=False):
    for name,checksum in plan['input_sha256'].items():public_identity(name,checksum)
    if libraries:
        parent=load_parent();parent.library_snapshot(parent.shared_metadata())


def source_graph(plan):
    """Public qualified native + accepted metabolic references, without RAW I/O.

    The old source result's nominal parameter block is not decoded for metadata.
    Its sealed SHA is linked by the independently replayed receipt, monitor and
    preservation closure. All actual array bytes stay behind the frozen gate.
    """
    for name in (*SOURCE_PUBLIC,*PARENT_PUBLIC):public_identity(name,plan['input_sha256'][name])
    for name in FAILED_V1_PUBLIC:public_identity(name,plan['input_sha256'][name])
    prior=read(FAILED_V1_PUBLIC[2]);closed=read(FAILED_V1_PUBLIC[3])
    need(prior['schema']=='dusp6_atp_contrast_ledger_saved_review_v1'
        and prior['protocol_sha256']==plan['input_sha256'][FAILED_V1_PUBLIC[0]]
        and prior['source_result_sha256']==plan['input_sha256'][FAILED_V1_PUBLIC[1]]
        and prior['passed'] is False and prior['source_stage_passed'] is False
        and prior['preservation_passed'] is True and prior['replay_complete'] is True
        and prior['numerical_criteria_passed'] is False,'FAILED_V1_SAVED_HISTORY')
    need(closed['schema']=='dusp6_atp_contrast_ledger_preservation_v1' and closed['preservation_passed'] is True
        and all(closed[key] is False for key in ('source_stage_passed','saved_review_passed',
            'external_monitor_passed','numerical_criteria_passed')) and closed['replay_complete'] is True
        and closed['protocol_sha256']==plan['input_sha256'][FAILED_V1_PUBLIC[0]]
        and closed['source_sha256']==plan['input_sha256'][FAILED_V1_PUBLIC[1]]
        and closed['saved_review_sha256']==plan['input_sha256'][FAILED_V1_PUBLIC[2]]
        and closed['failed_metric']=='ATP_contrast_balance_max_absolute_M' and closed['registered_limit_M']==1e-12
        and closed['failed_metric_value_M']>closed['registered_limit_M']
        and closed['complete_metabolic_solves']==12 and closed['published_observations']==140
        and closed['RAW_members']==51 and closed['all_other_registered_numerical_gates_passed'] is True,
        'FAILED_V1_CLOSURE_HISTORY')
    for name in FAILED_V2_PUBLIC:public_identity(name,plan['input_sha256'][name])
    saved_v2=read(FAILED_V2_PUBLIC[2]);closed_v2=read(FAILED_V2_PUBLIC[3])
    need(saved_v2['schema']=='dusp6_atp_contrast_ledger_saved_review_v2'
        and saved_v2['protocol_sha256']==plan['input_sha256'][FAILED_V2_PUBLIC[0]]
        and saved_v2['source_result_sha256']==plan['input_sha256'][FAILED_V2_PUBLIC[1]]
        and saved_v2['passed'] is saved_v2['source_stage_passed'] is saved_v2['numerical_criteria_passed'] is False
        and saved_v2['preservation_passed'] is saved_v2['all_published_rows_replayed'] is True
        and saved_v2['replay_complete'] is False
        and saved_v2['published_state_columns']==saved_v2['rate_columns_replayed']==saved_v2['q_columns_replayed']==80
        and saved_v2['paired_zero_rate_vectors_recomputed']==20,'FAILED_V2_SAVED_HISTORY')
    need(closed_v2['schema']=='dusp6_atp_contrast_ledger_preservation_v2'
        and closed_v2['preservation_passed'] is closed_v2['all_published_rows_replayed'] is True
        and all(closed_v2[key] is False for key in ('source_stage_passed','saved_review_passed',
            'external_monitor_passed','numerical_criteria_passed','replay_complete','paired_zero_grid_verified','ATP_balance_assessed'))
        and closed_v2['protocol_sha256']==plan['input_sha256'][FAILED_V2_PUBLIC[0]]
        and closed_v2['source_sha256']==plan['input_sha256'][FAILED_V2_PUBLIC[1]]
        and closed_v2['saved_review_sha256']==plan['input_sha256'][FAILED_V2_PUBLIC[2]]
        and closed_v2['complete_metabolic_solves']==6 and closed_v2['attempted_metabolic_solves']==7
        and closed_v2['published_observations']==80 and closed_v2['RAW_members']==27
        and closed_v2['paired_zero_rate_vectors_recomputed']==20 and closed_v2['future_writes']==0,
        'FAILED_V2_CLOSURE_HISTORY')
    native=load_parent().source_graph(plan)
    saved=read(PARENT_PUBLIC[2]);monitor=read(PARENT_PUBLIC[3]);closure=read(PARENT_PUBLIC[4])
    final_sha=plan['input_sha256'][PARENT_PUBLIC[0]];result_sha=plan['input_sha256'][PARENT_PUBLIC[1]]
    saved_sha=plan['input_sha256'][PARENT_PUBLIC[2]];monitor_sha=plan['input_sha256'][PARENT_PUBLIC[3]]
    need(saved['schema']=='dusp6_continuous_metabolism_saved_review_v1' and saved['protocol_sha256']==final_sha
        and saved['source_result_sha256']==result_sha and saved.get('failure') is None
        and all(saved.get(key) is True for key in ('passed','source_stage_passed','source_stage_accepted',
            'preservation_passed','replay_complete','numerical_criteria_passed','complete_protocol_replayed',
            'all_published_rows_replayed')) and saved['published_state_columns']==saved['rate_columns_replayed']==
            saved['q_columns_replayed']==140,'ACCEPTED_METABOLIC_PARENT_REPLAY')
    need(monitor['schema']=='dusp6_continuous_metabolism_exit_v1' and monitor['protocol_sha256']==final_sha
        and monitor['source_result_sha256']==result_sha and monitor['saved_review_sha256']==saved_sha
        and all(monitor.get(key) is True for key in ('passed','source_stage_passed','saved_review_passed'))
        and type(monitor['controller_returncode']) is int and monitor['controller_returncode']==0
        and monitor['stop_reason'] is None and monitor['owned_descendants_remaining_at_exit']==[],
        'ACCEPTED_METABOLIC_PARENT_MONITOR')
    need(closure['schema']=='dusp6_continuous_metabolism_preservation_v1' and closure['protocol_sha256']==final_sha
        and closure['source_sha256']==result_sha and closure['saved_review_sha256']==saved_sha
        and closure['monitor_sha256']==monitor_sha and closure['future_writes']==0
        and all(closure.get(key) is True for key in ('preservation_passed','source_stage_passed','saved_review_passed',
            'external_monitor_passed','numerical_criteria_passed','source_and_saved_library_audits_passed'))
        and closure['source_dataset_admission_sha256']==plan['input_sha256'][SOURCE_PUBLIC[1]],
        'ACCEPTED_METABOLIC_PARENT_CLOSURE')
    for row in (saved['raw'],monitor['raw_artifact'],closure['raw_artifact']):
        need(all(row.get(key)==PARENT_RAW[key] for key in ('bytes','sha256','mode')),'EXACT_PARENT_RAW_DESCRIPTOR')
    need(monitor['raw_artifact']['path']==closure['raw_artifact']['path']==PARENT_RAW['path'],'PARENT_RAW_PATH')
    return {**native,'failed_V2':{'source_stage_passed':False,'saved_review_passed':False,
        'numerical_criteria_passed':False,'preservation_passed':True,'replay_complete':False,
        'all_published_rows_replayed':True,'public_sha256':{name:plan['input_sha256'][name] for name in FAILED_V2_PUBLIC}},
        'failed_V1':{'source_stage_passed':False,'saved_review_passed':False,
        'numerical_criteria_passed':False,'preservation_passed':True,'replay_complete':True,
        'public_sha256':{name:plan['input_sha256'][name] for name in FAILED_V1_PUBLIC}},'parent_metabolic':{'protocol_sha256':final_sha,'source_sha256':result_sha,
        'saved_review_sha256':saved_sha,'monitor_sha256':monitor_sha,
        'closure_sha256':plan['input_sha256'][PARENT_PUBLIC[4]],'raw':dict(PARENT_RAW)}}


def source_snapshot(identities):return load_parent().source_snapshot(identities)


def parent_raw_snapshot():
    path=ROOT/PARENT_RAW['path'];directory=path.parent;item=directory.lstat()
    need(directory.resolve()==directory and stat.S_ISDIR(item.st_mode) and item.st_uid==os.getuid()==1000
        and stat.S_IMODE(item.st_mode)==0o700 and {child.name for child in directory.iterdir()}=={'raw.npz'},
        'PARENT_RAW_DIRECTORY')
    item=path.lstat()
    need(item.st_uid==1000 and stat.S_IMODE(item.st_mode)==0o600,'PARENT_RAW_MODE_OWNER')
    row=identity(PARENT_RAW['path'],47869)
    need(row=={key:PARENT_RAW[key] for key in ('bytes','sha256','mode')},'ACCEPTED_PARENT_RAW_BYTES')
    return row


def load_parent_arrays(np):
    before=parent_raw_snapshot();payload=(ROOT/PARENT_RAW['path']).read_bytes()
    need(len(payload)==47869 and hashlib.sha256(payload).hexdigest()==PARENT_RAW['sha256'],'SEALED_PARENT_RAW_BEFORE_PARSE')
    helpers=held_functions(PARENT_READER,('read_owned_npz','numeric'))
    records=helpers.read_owned_npz(payload,complete=True);arrays={}
    wanted=('initial',*(label+'_'+field for label in segment_labels() for field in ('times','states','rates')))
    # read_owned_npz completes every header/CRC before the first float decode.
    for name in wanted:
        rows=20 if '_baseline_' in name else 10
        shape=(29,) if name=='initial' else ((rows,) if name.endswith('_times') else
            (29,rows) if name.endswith('_states') else (17,rows))
        arrays[name]=helpers.numeric(records[name],shape=shape)
    need(parent_raw_snapshot()==before,'PARENT_RAW_CHANGED_AFTER_PARSE')
    return arrays


def phase_inventory():
    rows={};seen=set()
    for name in PHASE_FILES:
        path=ROOT/name
        if not path.exists():need(not path.is_symlink(),'DANGLING_OWNED_PATH');continue
        item=path.lstat();inode=(item.st_dev,item.st_ino)
        need(path.resolve()==path and stat.S_ISREG(item.st_mode) and item.st_nlink==1
            and item.st_uid==os.getuid() and inode not in seen,'UNIQUE_OWNED_FILE')
        rows[name]=item.st_size;seen.add(inode)
    return rows


def component_pending(present,target,extra):
    need(type(extra) is int and extra>=0 and (target is None or target in PHASE_FILES),'PENDING_REGISTERED_OUTPUT')
    groups=((AUTHOR_FILES,122880),((SAVED_PRODUCER,SAVED_TEST,SAVED_REVIEW),126976),((ROOT_PRODUCER,),40960),
        ((DRAFT,FINAL,PEER_REVIEW,ROOT_REVIEW),32768),((RAW,),262144),((RESULT,),131072),
        ((FINDINGS,),16384),((CLOSURE,),8192),((LOG,EXIT),16384))
    for names,cap in groups:
        need(sum(present.get(name,0) for name in names)+(extra if target in names else 0)<=cap,'COMPONENT_PENDING_CAP')
    need(sum(present.values())+extra<=1048576,'WHOLE_PENDING_CAP')


def resources(plan,extra=0,pre=False,baseline=None,scan=True):
    public_identity(POLICY,POLICY_SHA)
    need(type(extra) is int and extra>=0,'PENDING_BYTES')
    policy=read(POLICY);present=phase_inventory();actual=sum(present.values());component_pending(present,None,extra)
    scope=policy[PHASE+'_scope']
    need(scope['maximum_complete_bytes']==1048576 and scope['phase_files']==list(PHASE_FILES),'SEALED17_SCOPE')
    if scan:
        nonphase=sum(path.stat().st_size for path in ROOT.rglob('*')
            if path.relative_to(ROOT).as_posix() not in PHASE_FILES and path.is_file())
        if baseline is not None:baseline['nonphase']=max(nonphase,baseline.get('nonphase',0));nonphase=baseline['nonphase']
    else:
        need(type(baseline) is dict and type(baseline.get('nonphase')) is int,'EXPLICIT_NONPHASE_BASELINE')
        nonphase=baseline['nonphase']
    future=sum(row['remaining_bytes'] for row in policy['open_phases'].values())
    future+=policy['reserved_future_output_bytes']+sum(policy['new_private_caches'].values())
    need(policy['open_phases'][PHASE]['remaining_bytes']==1048576,'FULL_CURRENT_PHASE_RESERVE')
    upper=nonphase+future
    free=shutil.disk_usage(ROOT).free;usage=resource.getrusage(resource.RUSAGE_SELF)
    memory=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
        if line.startswith('MemAvailable:'))
    need(upper<=policy['maximum_project_path_visible_bytes'] and free-future-extra>=policy['minimum_filesystem_free_bytes']
        and memory>=LIMITS['prelaunch_MemAvailable_bytes' if pre else 'live_MemAvailable_bytes']
        and usage.ru_utime+usage.ru_stime<=60 and usage.ru_maxrss*1024<=402653184
        and os.sched_getaffinity(0)=={0},'P134_RESOURCE_ENVELOPE')
    return {'phase_bytes':actual,'nonphase_project_bytes':nonphase,'project_upper_bound':upper,
        'project_composed_snapshot_bytes':nonphase+actual,'project_snapshot_is_atomic':False,
        'full_nonphase_scan':scan,'reserved_remaining_bytes':future,'filesystem_free_bytes':free,'MemAvailable_bytes':memory}


def write_exclusive(name,body,cap,guard):
    need(type(body) is bytes and len(body)<=cap and name in PHASE_FILES,'OWNED_PUBLICATION_CAP')
    component_pending(phase_inventory(),name,len(body));guard(len(body))
    with os.fdopen(os.open(ROOT/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600),'wb') as stream:
        need(stream.write(body)==len(body),'COMPLETE_PUBLIC_WRITE');stream.flush();os.fsync(stream.fileno())


def direct_debit(np,meter):
    # Preserve the preregistered signed multiply-then-divide operation order.
    return np.asarray([(-381.*float(value))/TARGET_VOLUME for value in meter],dtype=np.float64)


def resolved(np,coarse,fine):
    discrepancy=np.abs(fine-coarse)
    same_sign=((coarse>0)&(fine>0))|((coarse<0)&(fine<0))
    return discrepancy,((np.abs(fine)>discrepancy)&same_sign)


def contrast_summary(np,coarse,fine):
    discrepancy,significance=resolved(np,coarse,fine)
    return {'coarse_delta_M':coarse.tolist(),'fine_delta_M':fine.tolist(),
        'absolute_contrast_discrepancy_M':discrepancy.tolist(),'empirically_resolved':significance.tolist(),
        'rule':'abs(fine_delta)>abs(fine_delta-coarse_delta) and same nonzero sign',
        'error_bound_or_required_amplitude_claimed':False}


def assess(np,core,traces,initial,source,parent_arrays,parameters,*,legacy_assessor):
    # Both biological29 blocks get the original state/rate/pool/P constraints.
    # Only the loaded block is compared to actual source quadrature amounts.
    loaded={label:SimpleNamespace(y=trace.y[:29],t=trace.t,observed_rates=trace.observed_rates,
        observed_q=trace.observed_q) for label,trace in traces.items()}
    result=dict(legacy_assessor(np,core,loaded,initial,source));paired={};auxiliary_zero=True
    for label,trace in traces.items():
        values=trace.y if state_rows(label)==29 else trace.y[29:58]
        if state_rows(label)==29:rates=trace.observed_rates
        else:
            columns=[]
            for column in values.T:
                observed=core.rates(dict(zip(core.STATE_NAMES,map(float,column[:27]))),parameters)
                columns.append([observed[name] for name in core.RATE_NAMES])
            rates=np.asarray(columns,dtype=np.float64).T
        need(np.isfinite(rates).all(),'FINITE_PAIRED_ZERO_GRID_RATES')
        auxiliary_zero=bool(auxiliary_zero and (values[27:29]==0).all())
        paired[label]=SimpleNamespace(y=values,t=trace.t,observed_rates=rates,observed_q=np.zeros(len(trace.t)))
    zero_amounts=SimpleNamespace(amounts={case:np.zeros(9) for case in SOURCE_CASES})
    pair_audit=legacy_assessor(np,core,paired,initial,zero_amounts)
    pair_checks={key:float(pair_audit[key]) for key in ('state_max_scaled','rate_max_scaled',
        'four_pool_drift_max_scaled','extended_formal_P_drift_max_scaled')}
    standalone_state=standalone_meter=0.
    for accuracy in ACCURACIES:
        zero=traces[accuracy+'_zero']
        for case in SOURCE_CASES:
            current=paired[accuracy+'_'+case]
            need(np.array_equal(current.t,zero.t),'MATCHED_STANDALONE_ZERO_GRID')
            standalone_state=max(standalone_state,scaled_error(np,current.y[:28],zero.y[:28],1e-10,1e-5))
            standalone_meter=max(standalone_meter,scaled_error(np,current.y[28],zero.y[28],1e-26,1e-5))
    pair_checks.update(vs_standalone_first28_max_scaled=standalone_state,
        vs_standalone_meter_max_scaled=standalone_meter,auxiliaries_numeric_zero_verified=auxiliary_zero,
        external_zero_interpolation_used=False)
    pair_checks['passed']=bool(max(value for value in pair_checks.values() if type(value) is float)<=1.
        and auxiliary_zero)
    need(np.array_equal(initial.view(np.uint64),parent_arrays['initial'].view(np.uint64)),'PARENT_INITIAL29_EXACT_BITS')
    parent_state=parent_meter=parent_rate=0.
    for label in segment_labels():
        trace=loaded[label];old=parent_arrays[label+'_states']
        need(old.shape==(29,trace.y.shape[1]) and np.array_equal(trace.t,parent_arrays[label+'_times']),
            'PARENT29_GRID_SHAPE')
        parent_state=max(parent_state,scaled_error(np,trace.y[:28],old[:28],1e-10,1e-5))
        parent_meter=max(parent_meter,scaled_error(np,trace.y[28],old[28],1e-26,1e-5))
        parent_rate=max(parent_rate,scaled_error(np,trace.observed_rates,parent_arrays[label+'_rates'],1e-9,1e-4))
    ATP=core.STATE_NAMES.index('ATP');balance_max=0.;diagnostics={};paired_contrasts={};drift={}
    for case in SOURCE_CASES:
        coarse=traces['coarse_'+case];fine=traces['fine_'+case]
        difference,significance=resolved(np,coarse.y[58:],fine.y[58:])
        direct_coarse=direct_debit(np,coarse.y[28]);direct_fine=direct_debit(np,fine.y[28])
        direct_difference,direct_significance=resolved(np,direct_coarse,direct_fine)
        residual={};paired_delta={};reference_delta={}
        for accuracy,trace in (('coarse',coarse),('fine',fine)):
            zero=traces[accuracy+'_zero'];need(np.array_equal(trace.t,zero.t),'MATCHED_ZERO_GRID')
            residual[accuracy]=balance_residuals(trace.y[ATP],trace.y[29+ATP],trace.y[58:],trace.y[28],TARGET_VOLUME)
            balance_max=max(balance_max,max(map(abs,residual[accuracy])))
            paired_delta[accuracy]=trace.y[ATP]-trace.y[29+ATP]
            reference_delta[accuracy]=trace.y[29+ATP]-zero.y[ATP]
        paired_contrasts[case]=contrast_summary(np,paired_delta['coarse'],paired_delta['fine'])
        drift[case]=contrast_summary(np,reference_delta['coarse'],reference_delta['fine'])
        diagnostics[case]={'coarse_contributions_M':coarse.y[58:].tolist(),'fine_contributions_M':fine.y[58:].tolist(),
            'absolute_contribution_discrepancy_M':difference.tolist(),'empirically_resolved':significance.tolist(),
            'coarse_direct_debit_M':direct_coarse.tolist(),'fine_direct_debit_M':direct_fine.tolist(),
            'absolute_direct_debit_discrepancy_M':direct_difference.tolist(),
            'direct_debit_empirically_resolved':direct_significance.tolist(),
            'coarse_balance_residual_M':residual['coarse'],'fine_balance_residual_M':residual['fine'],
            'rule':'abs(fine)>abs(fine-coarse) and same nonzero sign','error_bound_or_required_amplitude_claimed':False}
    precision={}
    for accuracy in ACCURACIES:
        precision[accuracy]={};zero=traces[accuracy+'_zero']
        for case in ('no_EGF','EGF_1nM'):
            standard=traces[accuracy+'_'+case];tight=traces[accuracy+'_'+case+'_tight']
            standard_contrast=standard.y[ATP]-zero.y[ATP];tight_contrast=tight.y[ATP]-zero.y[ATP]
            standard_paired=standard.y[ATP]-standard.y[29+ATP];tight_paired=tight.y[ATP]-tight.y[29+ATP]
            standard_drift=standard.y[29+ATP]-zero.y[ATP];tight_drift=tight.y[29+ATP]-zero.y[ATP]
            precision[accuracy][case]={'first28_states_max_absolute_M':float(np.max(np.abs(standard.y[:28]-tight.y[:28]))),
                'contributions_max_absolute_M':np.max(np.abs(standard.y[58:]-tight.y[58:]),axis=1).tolist(),
                'direct_contribution_max_absolute_M':float(np.max(np.abs(direct_debit(np,standard.y[28])-direct_debit(np,tight.y[28])))),
                'meter_max_absolute_mol':float(np.max(np.abs(standard.y[28]-tight.y[28]))),
                'ATP_contrast_max_absolute_M':float(np.max(np.abs(standard_contrast-tight_contrast))),
                'paired_zero_first28_max_absolute_M':float(np.max(np.abs(standard.y[29:57]-tight.y[29:57]))),
                'paired_ATP_contrast_max_absolute_M':float(np.max(np.abs(standard_paired-tight_paired))),
                'paired_zero_reference_drift_max_absolute_M':float(np.max(np.abs(standard_drift-tight_drift)))}
    result.update(parent_first28_max_scaled=parent_state,parent_meter_max_scaled=parent_meter,
        parent_rate_max_scaled=parent_rate,ATP_contrast_balance_max_absolute_M=balance_max,
        ATP_ledger_diagnostics=diagnostics,source_precision=precision,paired_zero_checks=pair_checks,
        ATP_contrasts_vs_paired_zero=paired_contrasts,paired_zero_reference_drift=drift)
    result['passed']=bool(result['passed'] and max(parent_state,parent_meter)<=1.
        and balance_max<=1e-12 and pair_checks['passed'])
    need(set(result)==set(ASSESSMENT_FIELDS),'COMPLETE_ASSESSMENT_SCHEMA')
    return result


class CheckedJournal:
    """Own29/66-state namespace/caps around the held append-close-fsync writer."""
    def __init__(self,np,path,journal_class,guard):
        self.np=np;self.guard=guard;self.keys=set();self.expanded=0
        self.inner=journal_class(np,path,maximum_bytes=262144)

    def append(self,arrays):
        need(not self.keys&set(arrays) and set(arrays)<=set(raw_names()),'FRESH_OWNED_RAW_MEMBERS')
        pending=expanded=0
        for name,value in arrays.items():
            array=self.np.asarray(value)
            need(array.dtype in (self.np.dtype('float64'),self.np.dtype('uint8')),'OWNED_NUMERIC_DTYPE')
            buffer=io.BytesIO();self.np.save(buffer,array,allow_pickle=False);size=buffer.tell()
            need(size<=131072,'PER_NPY_CAP');expanded+=size
            if name in ('shared_recipe','source_request'):
                cap=65536 if name=='shared_recipe' else 16384
                need(array.ndim==1 and array.dtype==self.np.dtype('uint8') and array.size<=cap,'COMPLETE_DOCUMENT_CAP')
            pending+=size+size//1000+256+2*len(name)
        need(self.expanded+expanded<=172648,'EXPANDED_RAW_CAP')
        self.guard(pending+4096)
        self.inner.append(arrays);self.keys.update(arrays);self.expanded+=expanded


def owned_raw_record(authorized,journal):
    # Authorization precedes constructor assignment: a failed constructor may
    # already have created a durable opaque prefix. Do not invent its members.
    need(authorized is True,'RAW_NAMESPACE_UNAVAILABLE')
    path=ROOT/RAW;directory=path.parent;item=directory.lstat()
    need(directory.resolve()==directory and stat.S_ISDIR(item.st_mode) and item.st_uid==os.getuid()==1000
        and stat.S_IMODE(item.st_mode)==0o700 and {child.name for child in directory.iterdir()}<={'raw.npz'},
        'OWNED_RAW_DIRECTORY')
    if not path.exists():
        need(not path.is_symlink() and journal is None,'OWN_RAW_DISAPPEARED')
        return {'path':RAW,'present':False,'member_accounting_available':False}
    row=identity(RAW,262144);need(row['mode']==0o600,'OWN_RAW_MODE')
    return {'path':RAW,'present':True,**row,'member_accounting_available':journal is not None,
        'completed_append_members':sorted(journal.keys) if journal is not None else None,
        'expanded_NPY_bytes':journal.expanded if journal is not None else None}


def failure_record(error):
    message=str(error)
    return {'type':type(error).__name__[:40],'code':message[:160],
        'complete_message_sha256':hashlib.sha256(message.encode(errors='replace')).hexdigest()}


def finish_checks(report,checks):
    flags={};failures={}
    for label,function in checks.items():
        try:function();flags[label]=True
        except Exception as error:
            flags[label]=False;failures[label]=failure_record(error);report['passed']=False
            if report.get('failure') is None:report['failure']=failures[label]
    report['preservation_checks']=flags
    if failures:report['final_check_failure']=failures
    return flags


def bounded_result(report):
    payload=encoded(report)
    if len(payload)<=131072:return payload
    keep=('protocol_sha256','peer_sha256','metadata_contract_sha256','input_sha256','approval_sha256',
        'scope','individual_continuous_integrals_certified','offgrid_zero_interpolation_certified',
        'external_zero_interpolation_used','contrast_reference','constant_core_coordinates_eliminated',
        'internal_state_counts','first_domain_failure',
        'source_identity','parent_reference','raw','preservation_checks','all_inputs_unchanged_after',
        'source_unchanged_after','parent_reference_unchanged_after','libraries_unchanged_after',
        'final_check_failure','elapsed_seconds')
    fallback={key:report.get(key) for key in keep}
    fallback.update(schema=PHASE+'_result',passed=False,failure={'code':'RESULT_CAP'},
        pre_publication_failure=report.get('failure'),candidate_bytes=len(payload),
        candidate_sha256=hashlib.sha256(payload).hexdigest())
    body=encoded(fallback);need(len(body)<=131072,'FALSE_RESULT_CAP');return body


def main(plan_sha,peer_sha):
    started=time.monotonic();prior_handler=signal.getsignal(signal.SIGALRM)
    def expired(*_):raise TimeoutError('CONTRAST_WORK_OR_WHOLE_WALL')
    plan=read(FINAL);require_plan(plan,True);verify_approvals(plan,plan_sha,peer_sha)
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,max(.001,started+70.-time.monotonic()))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(60,60))
    report={'schema':PHASE+'_result','passed':False,'failure':None,'protocol_sha256':plan_sha,'peer_sha256':peer_sha,
        'metadata_contract_sha256':plan['metadata_contract_sha256'],'input_sha256':plan['input_sha256'],
        'approval_sha256':plan['approval_sha256'],'segments':[],'scope':'solver_integrated_contrast_ledgers',
        'individual_continuous_integrals_certified':False,'offgrid_zero_interpolation_certified':False,'external_zero_interpolation_used':False,
        'contrast_reference':'jointly_integrated_paired_zero','constant_core_coordinates_eliminated':True,
        'internal_state_counts':INTERNAL_STATE_COUNTS,'first_domain_failure':None,
        'physical_source_clock_validated':False,'biological_completion_or_experimental_prediction_claimed':False,
        'new_native_source_or_LP_solves':0,'new_HTTP_calls':0,'new_private_bytes':0,
        'new_private_bytes_scope':'outside_exact17_phase_paths'}
    public_acquired=False;source_before=parent_before=library_before=packages=runtime=None
    baseline={};journal=None;raw_authorized=False;prior_umask=None
    try:
        authenticate(plan,libraries=False);public_acquired=True
        admitted=source_graph(plan);parent=load_parent()
        report['resources_before']=resources(plan,pre=True,baseline=baseline)
        packages=parent.shared_metadata();library_before=parent.library_snapshot(packages)
        np,scipy,solve,origins=parent.numerical_modules(packages)
        runtime=SimpleNamespace(np=np,scipy=scipy,solve=solve,origins=origins)
        source_before=parent.source_snapshot(admitted['identities']);parent_before=parent_raw_snapshot()
        forcing=held_functions(FORCING,('DenseStep','PiecewiseProjection','native_birth_rate'))
        source=parent.make_source(np,forcing,admitted['identities'],admitted['source_protocol_sha256'],
            admitted['source_metadata_contract_sha256']);source_before=source.identities
        parent_arrays=load_parent_arrays(np)
        report.update(source_identity=admitted,parent_reference=dict(PARENT_RAW),
            library_snapshot_before=library_before,loaded_origins=origins)
        recipe=parent.compile_recipe_source();recipe_bytes=encoded(recipe)
        need(recipe['schema']=='dusp6_continuous_recipe_v1' and len(recipe_bytes)<=65536,'UNCHANGED_COMPLETE_RECIPE')
        native_admission={key:value for key,value in admitted.items() if key not in ('parent_metabolic','failed_V1','failed_V2')}
        request={'schema':'continuous_DUSP6_source_request_v1','admission':native_admission,
            'headers':source.headers,'qconstants':source.qconstants,
            'quadrature_amounts_mol':{case:source.amounts[case].tolist() for case in SOURCE_CASES},
            'sparse_interpolation':False,'source_meter_requested_units':'mol_per_reference_cell_hypothesis'}
        request_bytes=encoded(request);need(len(request_bytes)<=16384,'UNCHANGED_SOURCE_REQUEST_CAP')
        path=ROOT/RAW
        need(not path.exists() and not path.parent.exists() and path.parent.resolve()==path.parent,'FRESH_RUN_NAMESPACE')
        prior_umask=os.umask(0o077);path.parent.mkdir(mode=0o700);raw_authorized=True
        def raw_guard(extra):
            component_pending(phase_inventory(),RAW,extra)
            resources(plan,extra=extra,pre=False,baseline=baseline,scan=False)
        journal_class=held_functions(HELPER,('ArrayJournal',)).ArrayJournal
        journal=CheckedJournal(np,path,journal_class,raw_guard)
        journal.append({'shared_recipe':np.frombuffer(recipe_bytes,dtype=np.uint8),
            'source_request':np.frombuffer(request_bytes,dtype=np.uint8)})
        core=parent.load_core()
        traces,initial,parameters=execute(np,solve,core,journal,report,source,
            volume=TARGET_VOLUME,legacy_factory=parent.continuous_rhs)
        report['nominal_parameters']=parameters
        report['assessment']=assess(np,core,traces,initial,source,parent_arrays,parameters,legacy_assessor=parent.assess)
        need(len(journal.keys)==51 and sum(trace.y.shape[1] for trace in traces.values())==140,
            'COMPLETE12_140_51_NAMESPACE')
        need(report['assessment']['passed'] is True,'REGISTERED_NUMERICAL_CRITERIA')
        report['passed']=True
    except Exception as error:
        report['passed']=False;report['failure']=failure_record(error)
        if report['segments'] and report['segments'][-1].get('first_domain_failure'):
            report['first_domain_failure']=report['segments'][-1]['first_domain_failure']
    try:
        # Restore the original WHOLE deadline, never a fresh90-second allowance.
        signal.setitimer(signal.ITIMER_REAL,max(.001,started+90.-time.monotonic()))
        def public_after():
            need(public_acquired,'PUBLIC_BASELINE_UNAVAILABLE')
            authenticate(plan,libraries=False);verify_approvals(plan,plan_sha,peer_sha)
        def source_after():
            need(source_before is not None,'SOURCE_BASELINE_UNAVAILABLE')
            need(source_snapshot(source_before)==source_before,'NATIVE_SOURCE_CHANGED_AFTER')
        def parent_after():
            need(parent_before is not None,'PARENT_BASELINE_UNAVAILABLE')
            need(parent_raw_snapshot()==parent_before,'PARENT_REFERENCE_CHANGED_AFTER')
        def libraries_after():
            need(library_before is not None,'LIBRARY_BASELINE_UNAVAILABLE')
            verifier=load_parent()
            need(verifier.library_snapshot(packages)==library_before,'LIBRARIES_CHANGED_AFTER')
            if runtime is not None:
                need(verifier.module_origins(packages,runtime.np,runtime.scipy)==runtime.origins,'LOADED_ORIGINS_CHANGED_AFTER')
        def raw_after():report['raw']=owned_raw_record(raw_authorized,journal)
        def resources_after():
            need(public_acquired,'PUBLIC_BASELINE_UNAVAILABLE')
            report['resources_after']=resources(plan,pre=False,baseline=baseline)
        def wall_after():
            report['elapsed_seconds']=float(time.monotonic()-started)
            need(report['elapsed_seconds']<90.,'WHOLE_CONTRAST_WALL')
        flags=finish_checks(report,{'public':public_after,'source':source_after,'parent':parent_after,
            'libraries':libraries_after,'raw':raw_after,'resources':resources_after,'whole_wall':wall_after})
        report.update(all_inputs_unchanged_after=flags['public'],source_unchanged_after=flags['source'],
            parent_reference_unchanged_after=flags['parent'],libraries_unchanged_after=flags['libraries'])
        payload=bounded_result(report)
        write_exclusive(RESULT,payload,131072,lambda extra:resources(plan,extra=extra,pre=False,baseline=baseline))
        return strict_json(payload)['passed']
    finally:
        signal.setitimer(signal.ITIMER_REAL,0.);signal.signal(signal.SIGALRM,prior_handler)
        if prior_umask is not None:os.umask(prior_umask)


if __name__=='__main__':
    import sys
    if len(sys.argv)!=3:raise SystemExit('PLAN_SHA PEER_SHA required')
    raise SystemExit(0 if main(sys.argv[1],sys.argv[2]) else 1)
