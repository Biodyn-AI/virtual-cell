"""Compare pinned public reference receipts; never open sequence bodies."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]
PHASE = 'historical_reference_comparison_v1'
POLICY = 'results/resource_budget_phase_v78.json'
RESULT = 'results/historical_reference_comparison_v1.json'
HISTORICAL = 'results/unisave_historical_isoforms_v2.json'
CLOSURE = 'results/unisave_historical_isoforms_preservation_v2.json'
PTEN = 'results/pten_sequence_compatibility_v2.json'
S6K = 'results/s6k_reference_identity_v1.json'
AUTHOR_FILES = ('scripts/compare_historical_references_v1.py',
    'tests/test_historical_reference_comparison_v1.py','docs/HISTORICAL_REFERENCE_COMPARISON_V1_PLAN.md')
ROOT_PRODUCER = 'code_history/review_historical_reference_comparison_root_v1.py'
SAVED_PRODUCER = 'code_history/review_historical_reference_comparison_saved_v1.py'
APPROVALS = ('results/historical_reference_comparison_root_review_v1.json',
    'results/historical_reference_comparison_prelaunch_review_v1.json')
PHASE_FILES = (*AUTHOR_FILES,ROOT_PRODUCER,SAVED_PRODUCER,
    'results/historical_reference_comparison_saved_review_v1.json',
    'models/historical_reference_comparison_draft_v1.json','models/historical_reference_comparison_v1.json',
    *APPROVALS,RESULT,'results/historical_reference_comparison_preservation_v1.json')
FIXED_PINS = {POLICY:'d8f85f922e4833466be89fda9a5ce17a02d82a062a0a3e1b10e3a6c86274357a',
    HISTORICAL:'7d437f94e3325357cc8c900ed80d86cba006f5b0a3c026cf19a634ccadda7dc5',
    CLOSURE:'a04a9fa267a97a65312d815e98453e48d6e8622e8f4077908b84b0175c25f1a8',
    PTEN:'93b5fdddd1fe3791e899fb2497816f3fb71d2ec9bc513597b8d08c2cbb0d98bd',
    S6K:'5ad6538cbc7d30e101ece08ad716a9a80e65a52021171eea98543213249fa9b3'}
INPUTS = (*FIXED_PINS,*AUTHOR_FILES,ROOT_PRODUCER,SAVED_PRODUCER)
LIMITS = {'CPU_seconds':30,'whole_wall_seconds':60,'RSS_bytes':268435456,
    'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944,
    'CPU_affinity':[0],'core_limit':0}


def require(condition, code):
    if not condition: raise ValueError(code)


def encoded(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def contract_digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes(),parse_constant=lambda value:(_ for _ in ()).throw(ValueError('NONFINITE')))


def sequence_reference(reference, length, checksum):
    require(type(length) is int and length > 0 and type(checksum) is str
        and re.fullmatch('[0-9a-f]{64}',checksum),'REFERENCE_SUMMARY')
    return {'reference':reference,'aa_count':length,'sequence_sha256':checksum}


def compare_references(historical, pten, s6k):
    """Compare whole normalized digests, preserving each named reference target."""
    require(all(historical[key] is True for key in
        ('passed','audit_completed','all_requested_identities_resolved')),'ACCEPTED_HISTORICAL')
    def target(parent, identifier):
        matches = [item for item in historical['parents'][parent]['isoforms'] if item['IsoId'] == identifier]
        require(len(matches) == 1 and matches[0]['status'] == 'resolved','RESOLVED_UNIQUE_TARGET')
        value = matches[0]['sequence']
        return sequence_reference(identifier+'@2017_candidate',value['aa_count'],value['sequence_sha256'])
    long = target('P60484','P60484-2')
    target('P23443','P23443-3')
    short = target('P23443','P23443-5')
    displayed = historical['parents']['P23443']['displayed_sequence']
    displayed = sequence_reference('P23443@entry182',displayed['aa_count'],displayed['sequence_sha256'])
    counterpart = pten['authorized_counterpart']
    require(counterpart['accession'] == 'NM_001304717.5' and counterpart['protein_id'] == 'NP_001291646.4'
        and counterpart['length'] == 8514 and counterpart['CDS_start_nt_1based'] == 326
        and counterpart['CDS_end_nt_1based'] == 2056
        and counterpart['GenBank_annotated_translation_equals_retained_RefSeq_Long'] is True,'RNA_REFERENCE')
    proof = counterpart['Long576_reference_checks']['P60484-2']['CUG_Met_initiation_hypothesis']
    require(proof['start_nt_1based'] == 326 and proof['last_coding_nt_1based'] == 2053
        and proof['start_codon'] == 'CUG' and proof['following_stop_codon'] == 'UGA'
        and proof['followed_by_stop'] is True and proof['translated_length'] == 576
        and proof['initiation_convention'] == 'CUG_initiator_Met_override'
        and proof['initiation_or_expression_experimentally_inferred'] is False
        and proof['exact_reference_match'] is False,'CONDITIONAL_TRANSLATION_PROOF')
    met = sequence_reference('NM_001304717.5:CUG_Met_hypothesis',576,proof['translated_sequence_sha256'])
    def old_long(name):
        item = pten['Long576_reference_checks'][name]
        return sequence_reference(name+'@retained_reference',item['length'],item['reference_sequence_sha256'])
    def kinase(name):
        item = s6k['RefSeq_sequences'][name]
        require(item['gene'] == 'RPS6KB1' and item['UniProt_sequence_exact_match'] is True,'KINASE_REFERENCE')
        return sequence_reference(name,item['length'],item['sequence_sha256'])
    pairs = [('pten_long_vs_CUGMet',long,met,True),
        ('pten_long_vs_retained_UniProt',long,old_long('P60484-2'),False),
        ('pten_long_vs_literal_RefSeq',long,old_long('NP_001291646.4'),False),
        ('s6k_displayed_vs_p85',displayed,kinase('NP_003152.1'),True),
        ('s6k_isoform5_vs_p70',short,kinase('NP_001258989.1'),False)]
    checks = []
    for name,left,right,expected in pairs:
        equal = left['sequence_sha256'] == right['sequence_sha256']
        require(not equal or left['aa_count'] == right['aa_count'],'EQUAL_HASH_LENGTH')
        checks.append({'name':name,'left':left,'right':right,'expected_equal':expected,
            'observed_equal':equal,'passed':equal == expected})
    require(long['aa_count'] == 576 and displayed['aa_count'] == 525
        and short['aa_count'] == 502,'HISTORICAL_LENGTHS')
    return {'schema':'historical_reference_comparison_facts_v1','passed':all(item['passed'] for item in checks),
        'checks':checks,'reference_pair':{'RNA_reference':'NM_001304717.5','RNA_nt':8514,
            'protein_reference':'P60484-2@entry166','protein_aa':576,'CDS_body_start_nt':326,
            'CDS_body_end_nt':2053,'start_codon':'CUG','following_stop_codon':'UGA',
            'following_stop_start_nt':2054,'following_stop_end_nt':2056,
            'initiation_convention':'CUG_initiator_Met_override',
            'sequence_compatible_under_declared_convention':checks[0]['observed_equal'],
            'cell_initiation_or_isoform_usage_inferred':False,'new_paired_cost_certified':False},
        'older_reference_mismatch_receipt_preserved':True}


def contracts():
    return {'schema':'historical_reference_comparison_contract_v1',
        'checks':['pten_long_vs_CUGMet','pten_long_vs_retained_UniProt','pten_long_vs_literal_RefSeq',
            's6k_displayed_vs_p85','s6k_isoform5_vs_p70'],'expected_equal':[True,False,False,True,False],
        'comparison':'whole normalized sequence SHA256 and explicit length; no sequence bodies',
        'coding_convention':'NM_001304717.5:326..2053, CUG initiator Met hypothesis, following UGA2054..2056',
        'cell_usage_or_initiation_inferred':False,'new_paired_cost_certified':False}


def profile_contract():
    return {'schema':PHASE,'maximum_code_bytes':81920,'maximum_result_bytes':8192,
        'independent_saved_review_maximum_bytes':20480,'result_path':RESULT,'new_private_bytes':0,
        'limits':LIMITS,'scope':'Pinned public reference receipts only; no primary bodies, cell usage, new cost validation or model calls.'}


def require_plan(plan, frozen=True):
    require(all(plan.get(key) == value for key,value in profile_contract().items())
        and plan.get('status') in ('DRAFT','FROZEN') and plan.get('phase_files') == list(PHASE_FILES)
        and set(plan.get('input_sha256',{})) == set(INPUTS)
        and re.fullmatch('[0-9a-f]{64}',str(plan.get('comparison_contract_sha256',''))),'PLAN')
    if frozen: require(plan['status'] == 'FROZEN' and set(plan['approval_sha256']) == set(APPROVALS),'APPROVAL_NAMES')


def verify_map(mapping):
    for name,checksum in mapping.items():
        path = ROOT/name
        require(not Path(name).is_absolute() and '..' not in Path(name).parts
            and path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT)
            and digest(path) == checksum,'PUBLIC_PIN')


def authenticate(plan):
    require(all(plan['input_sha256'].get(name) == checksum for name,checksum in FIXED_PINS.items()),'FIXED_PINS')
    verify_map(plan['input_sha256'])
    closure = read(ROOT/CLOSURE)
    require(all(closure[key] is True for key in ('source_stage_passed','preservation_passed',
        'independent_replay_passed','all_requested_identities_resolved','failed_V1_remains_false'))
        and closure['result_sha256'] == FIXED_PINS[HISTORICAL],'HISTORICAL_CLOSURE')
    verify_map({name:item['sha256'] for name,item in closure['entries'].items()})
    parent_plan = read(ROOT/'models/unisave_historical_isoforms_v2.json')
    verify_map(parent_plan['input_sha256']); verify_map(parent_plan['approval_sha256'])
    require(read(ROOT/HISTORICAL)['prior_failed_phase_passed'] is False,'PRIOR_FAILURE')


def verify_approvals(plan):
    verify_map(plan['approval_sha256'])
    require(all(read(ROOT/name)['passed'] is True for name in APPROVALS),'APPROVAL_FAILED')


def resources(plan, extra=0, prelaunch=False):
    policy = read(ROOT/POLICY)
    code = sum((ROOT/name).stat().st_size for name in PHASE_FILES if (ROOT/name).is_file())+extra
    project = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())+extra
    future = 81920-code+sum(row['remaining_bytes'] for name,row in policy['open_phases'].items() if name != PHASE)
    future += policy['reserved_future_output_bytes']
    memory = next(int(row.split()[1])*1024 for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:'))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    require(0 <= code <= 81920 and project+future < policy['maximum_project_path_visible_bytes']
        and shutil.disk_usage(ROOT).free-extra-future-sum(policy['new_private_caches'].values()) >= policy['minimum_filesystem_free_bytes']
        and memory >= LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
        and usage.ru_maxrss*1024 <= LIMITS['RSS_bytes'] and usage.ru_utime+usage.ru_stime < 30,'RESOURCES')


def write_result(path, report):
    payload = encoded(report)
    if len(payload) > 8192:
        report = {key:report[key] for key in ('schema','protocol_sha256','comparison_contract_sha256',
            'input_sha256','approval_sha256')}
        report.update(passed=False,failure={'code':'RESULT_CAP'},candidate_bytes=len(payload),
            candidate_sha256=hashlib.sha256(payload).hexdigest())
        payload = encoded(report)
    require(len(payload) <= 8192,'BOUNDED_RESULT')
    descriptor = os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    with os.fdopen(descriptor,'wb') as stream: stream.write(payload)
    return report


def run(protocol, expected_sha):
    started = time.monotonic(); os.umask(0o077)
    os.sched_setaffinity(0,{0}); resource.setrlimit(resource.RLIMIT_CORE,(0,0)); resource.setrlimit(resource.RLIMIT_CPU,(30,30))
    require(digest(protocol) == expected_sha,'PROTOCOL_SHA')
    plan = read(protocol); require_plan(plan); authenticate(plan); verify_approvals(plan)
    require(contract_digest(contracts()) == plan['comparison_contract_sha256'],'CONTRACT_SHA')
    require(not (ROOT/RESULT).exists() and not (ROOT/RESULT).is_symlink(),'FRESH_RESULT')
    resources(plan,prelaunch=True)
    report = {'schema':'historical_reference_comparison_result_v1','passed':False,'facts':None,'failure':None,
        'protocol_sha256':expected_sha,'comparison_contract_sha256':plan['comparison_contract_sha256'],
        'input_sha256':plan['input_sha256'],'approval_sha256':plan['approval_sha256'],
        'prior_failed_V1_preserved':True,'private_files_opened':0,'sequence_bodies_opened':0,
        'HTTP_calls':0,'ODE_calls':0,'LP_calls':0,'new_paired_cost_certified':False,
        'all_public_pins_unchanged_after':False}
    try:
        report['facts'] = compare_references(read(ROOT/HISTORICAL),read(ROOT/PTEN),read(ROOT/S6K))
        report['passed'] = report['facts']['passed']
        require(time.monotonic()-started < 60,'WALL_LIMIT')
        authenticate(plan); verify_approvals(plan); resources(plan,extra=len(encoded(report)))
        report['all_public_pins_unchanged_after'] = True
    except Exception as error:
        report.update(passed=False,failure={'code':'COMPARISON_FAILURE','exception_type':type(error).__name__})
    finally:
        try: authenticate(plan); verify_approvals(plan)
        except Exception as error:
            report.update(passed=False,all_public_pins_unchanged_after=False,
                failure={'code':'PUBLIC_PRESERVATION_FAILURE','exception_type':type(error).__name__})
    report['elapsed_seconds'] = time.monotonic()-started
    saved = write_result(ROOT/RESULT,report)
    print(json.dumps({'passed':saved['passed'],'result_sha256':digest(ROOT/RESULT)}))
    return saved['passed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True); parser.add_argument('--sha256',required=True)
    args = parser.parse_args()
    raise SystemExit(0 if run(ROOT/args.run,args.sha256) else 1)
