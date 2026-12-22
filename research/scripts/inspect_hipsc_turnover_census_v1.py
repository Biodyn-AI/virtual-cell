"""All-row selected-cell census; exact table algebra, without biological adoption."""
import argparse
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import io
import json
import os
from pathlib import Path
import re
import resource
import runpy
import shutil
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
PHASE = 'hipsc_turnover_census_v1'
POLICY = 'results/resource_budget_phase_v87.json'
SEMANTICS = 'results/hipsc_turnover_semantics_v1.json'
SOURCE_PLAN = 'models/hipsc_turnover_table_v1.json'
SOURCE_RESULT = 'results/hipsc_turnover_table_v1.json'
SOURCE_REVIEW = 'results/hipsc_turnover_table_saved_review_v1.json'
SOURCE_CLOSURE = 'results/hipsc_turnover_table_preservation_v1.json'
HELPER = 'scripts/inspect_hipsc_workbooks_v1.py'
INDEPENDENT_HELPER = 'code_history/review_hipsc_workbooks_saved_v2.py'
FIXED_PINS = {
    POLICY: 'f5630af9cdab031f59fa16c012e80f8cef14de1bec165a0e6b66426f14cb1e74',
    SEMANTICS: '2522b7cba66469c9d740a18c050987706c8ac21b7e8747a682cc26e428f725d6',
    SOURCE_PLAN: '151f4a6ffd60edf21b578b8a9ac0cefb38e7e3f9c9fc166faf475e6804d41256',
    SOURCE_RESULT: '545ab6ad439b66ab083fc4b1f2a5d12490664488b333ef5bef58a7fe63bd63b7',
    SOURCE_REVIEW: '06fba43b4fbace89c09820c4b192987062aa5f080fd500fa7d19c09b36680b99',
    SOURCE_CLOSURE: '9651262ecfdc7332056a0393b03198dd38858a83bb0d405b6964b7ba6eaa25e2',
    HELPER: 'f1636617676592067b50ee98e11fdc55631ed5b10621906a4b5fd888a78146d3',
    INDEPENDENT_HELPER: '19870f27a31cc509e49ecf39f89997b3ac61828605a0c2ae7bc8ddc6e7a60de3'}
HEADER = ['GeneNames','ProteinNames','UniProt','Protein_k','Protein_R2','Protein_CopyNumber','pI','GRAVY','MW','Length','Mean_ECPA']
SELECTED_COLUMNS = [0,2,3,4,5,8,9]
COLUMNS = [HEADER[index] for index in SELECTED_COLUMNS]
NUMERIC = COLUMNS[2:]
MAIN = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
REL = '{http://schemas.openxmlformats.org/package/2006/relationships}'
DOCREL = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
SOURCE_PRIVATE = Path('/home/ubuntu/.cache/vhcell-hipsc-turnover-table-v1')
SOURCE_FILES = {'object_mmc5.xlsx': {'bytes':275449,'sha256':'564f135ac459f9c7e8e23298f44045f17fa1e14d896ac38e168ae7a8b7a6e42a'},
    'exploration.json': {'bytes':28038,'sha256':'5fec99b7d0c8d8fca4b6e6e728c437cf607b7416d4eff9499533c123f7638c2e'},
    'inventory.json': {'bytes':2160,'sha256':'c041c8e8f279b0e0b93ce229c939e087c737b1fe7a3838255d7a9f31043ffa15'}}


def require(condition, code):
    if not condition: raise ValueError(code)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def contract_digest(value): return hashlib.sha256(encoded(value)).hexdigest()


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(65536), b''): checksum.update(block)
    return checksum.hexdigest()


def read(path):
    def pairs(rows):
        answer = {}
        for key, value in rows:
            require(key not in answer, 'DUPLICATE_JSON_KEY'); answer[key] = value
        return answer
    return json.loads(Path(path).read_bytes(), object_pairs_hook=pairs,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError('NONFINITE_JSON')))


def load_helper():
    path = (ROOT/HELPER).resolve()
    require(path == ROOT/HELPER and digest(path) == FIXED_PINS[HELPER], 'HELD_HELPER_PIN')
    return runpy.run_path(str(path), run_name='held_census_XML_utilities')


def numeric_value(token, kind, formula):
    """No trimming, floating-point conversion, quality cutoff or sign repair."""
    if formula: return None, 'formula_present'
    if token is None or kind is None: return None, 'missing_cell'
    if kind not in ('n','str','s','inlineStr'): return None, 'unsupported_numeric_type'
    if token == '': return None, 'empty_token'
    if not isinstance(token, str) or not re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?', token):
        return None, 'invalid_decimal'
    exponent = re.search('[eE]([+-]?[0-9]+)$', token)
    if len(token)>128 or exponent and abs(int(exponent[1]))>1000: return None, 'numeric_lexical_budget'
    return Fraction(token), None


def row_issues(row):
    return [[index, issue] for index in range(2,7)
        for _, issue in [numeric_value(row['values'][index],row['types'][index],bool(row['formula_mask']&(1<<index)))] if issue]


def growth_references():
    with localcontext() as context:
        context.prec = 80
        reference = str(Decimal(2).ln())
    return {'ln2_decimal_precision80': reference, 'centers': {str(hours):Fraction(reference)/hours for hours in (24,36)},
            'band': Fraction(1,10**60)}


def summarize(records):
    """Every product requires every row. Invalid values never yield a subset total."""
    numeric = [[] for _ in NUMERIC]; issue_counts = [Counter() for _ in NUMERIC]
    product_fields = {'N_times_k':[4,2], 'N_times_k_times_reported_Length':[4,2,6],
                      'N_times_k_times_reported_MW':[4,2,5]}
    products = {name:[] for name in product_fields}; genes=[]; accessions=[]; pairs=[]; complete=[]
    references = growth_references()
    growth = {key:dict(below_band=0,near_boundary=0,above_band=0,invalid_k=0) for key in references['centers']}
    rows = 0
    for row in records:
        require(row['issues'] == row_issues(row), 'NUMERIC_ISSUE_REPLAY')
        rows += 1; values = {}
        for offset,index in enumerate(range(2,7)):
            value, issue = numeric_value(row['values'][index],row['types'][index],bool(row['formula_mask']&(1<<index)))
            values[index] = value
            if issue: issue_counts[offset][issue] += 1
            else: numeric[offset].append(value)
        for name, fields in product_fields.items():
            if all(values[index] is not None for index in fields):
                product = Fraction(1)
                for index in fields: product *= values[index]
                products[name].append(product)
        genes.append(row['values'][0]); accessions.append(row['values'][1]); pairs.append(tuple(row['values'][:2]))
        complete.append(tuple(row['values']))
        for key, center in references['centers'].items():
            k = values[2]
            category = 'invalid_k' if k is None else 'below_band' if k<center-references['band'] else 'above_band' if k>center+references['band'] else 'near_boundary'
            growth[key][category] += 1
    stats = {}
    for name, known, issues in zip(NUMERIC,numeric,issue_counts):
        valid = len(known); all_rows = valid == rows
        stats[name] = dict(rows=rows,valid_rows=valid,invalid_rows=rows-valid,complete=all_rows,
            sum=str(sum(known,Fraction(0))) if all_rows else None,
            minimum=str(min(known)) if all_rows and rows else None,maximum=str(max(known)) if all_rows and rows else None,
            negative_rows=sum(value<0 for value in known),zero_rows=sum(value==0 for value in known),
            noninteger_rows=sum(value.denominator!=1 for value in known),issue_counts=dict(sorted(issues.items())))
        if name=='Protein_R2': stats[name]['outside_unit_interval_rows']=sum(value<0 or value>1 for value in known)
    def duplicate_count(items): return sum(count-1 for count in Counter(items).values())
    identity = {'GeneNames_missing':genes.count(None),'GeneNames_blank':genes.count(''),
        'UniProt_missing':accessions.count(None),'UniProt_blank':accessions.count(''),
        'distinct_GeneNames_strings':len({value for value in genes if value is not None}),
        'distinct_UniProt_strings':len({value for value in accessions if value is not None}),
        'duplicate_UniProt_rows':duplicate_count([value for value in accessions if value is not None]),
        'duplicate_gene_UniProt_pair_rows':duplicate_count([pair for pair in pairs if None not in pair]),
        'duplicate_complete_value_rows':duplicate_count(complete)}
    return {'rows':rows,'numeric_stats':stats,'literal_identity_audit':identity,
        'row_weighted_products':{name:{'rows':rows,'valid_rows':len(values),'complete':len(values)==rows,
            'sum':str(sum(values,Fraction(0))) if len(values)==rows else None,'physical_adoption':False}
            for name,values in products.items()},
        'unmatched_growth_sensitivity':{'ln2_decimal_precision80':references['ln2_decimal_precision80'],
            'ambiguity_band_per_h':str(references['band']),'counts':growth,'growth_context_matched':False,
            'rate_subtraction_performed':False,'biological_adoption':False},
        'biological_adoption':False,'unique_proteome_total_claimed':False,'quality_filter_applied':False}


def cell_text(cell, strings):
    kind = cell.get('t','n'); value = cell.find(MAIN+'v')
    if kind == 'inlineStr':
        inline = cell.find(MAIN+'is')
        token = '' if inline is None else ''.join((child.text or '') if child.tag==MAIN+'t' else
            ''.join(part.text or '' for part in child if part.tag==MAIN+'t') for child in inline if child.tag in (MAIN+'t',MAIN+'r'))
    else:
        token = None if value is None else value.text or ''
        if kind == 's' and token is not None:
            require(token.isdecimal() and int(token)<len(strings),'SHARED_STRING_INDEX'); token=strings[int(token)]
    return token,kind,cell.find(MAIN+'f') is not None,value is not None


def project_rows(payload, expected_rows=1931):
    helper=load_helper(); parts,_,_=helper['package_parts'](payload,{'remaining':67108864})
    root=ET.fromstring(helper['xml_bytes'](parts['xl/workbook.xml']))
    relations=ET.fromstring(helper['xml_bytes'](parts['xl/_rels/workbook.xml.rels']))
    sheets=root.findall(MAIN+'sheets/'+MAIN+'sheet')
    require(len(sheets)==1 and sheets[0].get('name')=='Table S4','SOURCE_SHEET')
    matches=[node for node in relations if node.get('Id')==sheets[0].get(DOCREL+'id')]
    require(len(matches)==1 and matches[0].get('TargetMode','Internal')!='External'
        and helper['sheet_part'](matches[0].get('Target'))=='xl/worksheets/sheet1.xml','SOURCE_SHEET_PART')
    strings,_=helper['shared_strings'](parts.get('xl/sharedStrings.xml'))
    raw=helper['xml_bytes'](parts['xl/worksheets/sheet1.xml'])
    stack=[]; nodes=[]; stored=0; data_seen=False; dimension=None
    for event,node in ET.iterparse(io.BytesIO(raw),events=('start','end')):
        if event=='start':
            stack.append(node.tag); nodes.append(node)
            if len(stack)==1: require(node.tag==MAIN+'worksheet','WORKSHEET_ROOT')
            if node.tag==MAIN+'sheetData':
                require(stack==[MAIN+'worksheet',MAIN+'sheetData'] and not data_seen,'DIRECT_SHEET_DATA'); data_seen=True
            if node.tag==MAIN+'row': require(stack==[MAIN+'worksheet',MAIN+'sheetData',MAIN+'row'],'DIRECT_ROW')
            continue
        if stack==[MAIN+'worksheet',MAIN+'dimension']: dimension=node.get('ref')
        if node.tag==MAIN+'row':
            stored+=1; require(stored<=expected_rows+1 and node.get('r')==str(stored),'SOURCE_ROW_ORDER')
            cells={}; previous=0
            for cell in node:
                require(cell.tag==MAIN+'c','ROW_CHILD')
                address=cell.get('r')
                if address is None: column=previous+1
                else:
                    match=re.fullmatch(r'([A-Z]+)([1-9][0-9]*)',address)
                    require(match is not None and int(match[2])==stored,'CELL_ADDRESS')
                    column=0
                    for letter in match[1]: column=column*26+ord(letter)-64
                require(column not in cells,'DUPLICATE_COLUMN'); cells[column]=cell; previous=column
            if stored==1:
                require(set(cells)==set(range(1,12)) and all(cells[index].find(MAIN+'f') is None for index in cells)
                    and [cell_text(cells[index],strings)[0] for index in range(1,12)]==HEADER,'FULL_HEADER')
            else:
                row={'row':stored,'values':[],'types':[],'formula_mask':0,'cache_mask':0,'issues':[]}
                for index,column in enumerate(SELECTED_COLUMNS):
                    if column+1 in cells: token,kind,formula,cache=cell_text(cells[column+1],strings)
                    else: token,kind,formula,cache=None,None,False,False
                    row['values'].append(token); row['types'].append(kind)
                    if formula: row['formula_mask']|=1<<index
                    if cache: row['cache_mask']|=1<<index
                row['issues']=row_issues(row); yield row
            nodes[-2].remove(node); node.clear()
        stack.pop(); nodes.pop()
    require(data_seen and stored==expected_rows+1 and dimension=='A1:K'+str(expected_rows+1),'COMPLETE_SOURCE_ROWS')

AUTHOR_FILES = ('scripts/inspect_hipsc_turnover_census_v1.py','tests/test_hipsc_turnover_census_v1.py',
    'docs/HIPSC_TURNOVER_CENSUS_V1_PLAN.md')
ROOT_PRODUCER = 'code_history/review_hipsc_turnover_census_root_v1.py'
SAVED_PRODUCER = 'code_history/review_hipsc_turnover_census_saved_v1.py'
RESULT = 'results/hipsc_turnover_census_v1.json'
APPROVALS = ('results/hipsc_turnover_census_root_review_v1.json','results/hipsc_turnover_census_prelaunch_review_v1.json')
PHASE_FILES = (*AUTHOR_FILES,ROOT_PRODUCER,SAVED_PRODUCER,'models/hipsc_turnover_census_draft_v1.json',
    'models/hipsc_turnover_census_v1.json',*APPROVALS,RESULT,'results/hipsc_turnover_census_saved_review_v1.json',
    'results/hipsc_turnover_census_preservation_v1.json')
INPUTS = (*FIXED_PINS,*AUTHOR_FILES,ROOT_PRODUCER,SAVED_PRODUCER)
PRIVATE = Path('/home/ubuntu/.cache/vhcell-hipsc-turnover-census-v1')
PRIVATE_NAMES = ('selected_rows.jsonl','inventory.json')
PUBLIC_CAP,PRIVATE_CAP,RESULT_CAP = 196608,2097152,49152
ROW_CAP,INVENTORY_CAP = 1048576,65536
LIMITS = {'CPU_seconds':60,'whole_wall_seconds':120,'RSS_bytes':536870912,
    'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944,'CPU_affinity':[0],'core_limit':0}


def contracts():
    return {'schema':'hipsc_turnover_census_contract_v1','source_protocol_sha256':FIXED_PINS[SOURCE_PLAN],
        'source_result_sha256':FIXED_PINS[SOURCE_RESULT],'source_review_sha256':FIXED_PINS[SOURCE_REVIEW],
        'source_closure_sha256':FIXED_PINS[SOURCE_CLOSURE],'semantics_sha256':FIXED_PINS[SEMANTICS],
        'source_cache':{'path':str(SOURCE_PRIVATE),'files':SOURCE_FILES},'sheet':'Table S4',
        'part':'xl/worksheets/sheet1.xml','dimension':'A1:K1932','source_stored_rows':1932,'data_rows':1931,
        'header':HEADER,'selected_columns_zero_based':SELECTED_COLUMNS,'selected_fields':COLUMNS,
        'row_format':{'row':'Literal sequential Excel row2..1932','values':'7literal strings|null; no normalization',
            'types':'7literal cell types|null','formula_mask':'Bit i corresponds selected field i',
            'cache_mask':'Bit i means original v child exists','issues':'[selected_index,code] for numeric fields'},
        'numeric_grammar':{'types':['n','str','s','inlineStr'],'formula_values_adopted':False,'whitespace_trimmed':False,
            'maximum_token_characters':128,'maximum_absolute_exponent':1000,'arithmetic':'Exact Fraction(decimal token)',
            'issue_priority':['formula_present','missing_cell','unsupported_numeric_type','empty_token','invalid_decimal','numeric_lexical_budget']},
        'summary_scope':'All1931required rows per metric or sum/min/maxNone; no valid-subset subtotal; negatives retained.',
        'product_fields':{'N_times_k':[4,2],'N_times_k_times_reported_Length':[4,2,6],'N_times_k_times_reported_MW':[4,2,5]},
        'reported_k_unit':'h^-1','reported_N_basis':'Estimated copies/cell; same-study calibration',
        'unresolved_ownership':True,'Length_reference_and_units_adopted':False,'MW_physical_units_adopted':False,
        'growth_sensitivity':{'doubling_hours':[24,36],'ln2_reference':'Decimal(2).ln precision80',
            'ambiguity_band_per_h':'1e-60','context_matched':False,'subtraction_or_clipping':False},
        'GeneNames_or_UniProt_split':False,'deduplication_performed':False,'quality_filter_applied':False,
        'Mean_ECPA_interpreted':False,'biological_adoption':False,'new_HTTP_model_LP_ODE_fit_or_MCF10A_transfer':False}


def profile_contract():
    return {'schema':PHASE,'maximum_code_bytes':PUBLIC_CAP,'maximum_result_bytes':RESULT_CAP,
        'independent_saved_review_maximum_bytes':49152,'result_path':RESULT,'limits':LIMITS,
        'private_journal':{'path':str(PRIVATE),'maximum_bytes':PRIVATE_CAP},
        'maximum_selected_rows_bytes':ROW_CAP,'maximum_inventory_bytes':INVENTORY_CAP,'new_HTTP_requests':0}


def require_plan(plan,frozen=True):
    require(all(plan.get(key)==value for key,value in profile_contract().items())
        and plan.get('status') in ('DRAFT','FROZEN') and plan.get('phase_files')==list(PHASE_FILES)
        and set(plan.get('input_sha256',{}))==set(INPUTS)
        and re.fullmatch('[0-9a-f]{64}',str(plan.get('metadata_contract_sha256',''))) is not None,'PLAN')
    if frozen: require(plan['status']=='FROZEN' and set(plan.get('approval_sha256',{}))==set(APPROVALS),'APPROVAL_NAMES')


def verify_map(mapping):
    for name,checksum in mapping.items():
        path=ROOT/name
        require(not Path(name).is_absolute() and '..' not in Path(name).parts and path.is_file()
            and not path.is_symlink() and path.resolve().is_relative_to(ROOT) and digest(path)==checksum,'PUBLIC_INPUT_PIN')


def authenticate(plan):
    require(all(plan['input_sha256'].get(name)==value for name,value in FIXED_PINS.items()),'FIXED_PINS')
    verify_map(plan['input_sha256'])
    # Follow only public maps after authenticating the containing receipts.
    closed=read(ROOT/SOURCE_CLOSURE)
    require(all(closed.get(key) is True for key in ('preservation_passed','source_stage_passed','independent_replay_passed')),
        'ACCEPTED_SOURCE_CLOSURE')
    verify_map({name:row['sha256'] for name,row in closed['entries'].items()})
    require(all((ROOT/name).stat().st_size==row['bytes'] for name,row in closed['entries'].items()),'SOURCE_CLOSURE_BYTES')
    old=read(ROOT/SOURCE_PLAN); verify_map(old['input_sha256']); verify_map(old['approval_sha256'])
    source=read(ROOT/SOURCE_RESULT); review=read(ROOT/SOURCE_REVIEW)
    require(source['passed'] is True and review['passed'] is True
        and source['protocol_sha256']==FIXED_PINS[SOURCE_PLAN]
        and source['source_checksum']['matched'] is True
        and source['private_journal']['path']==str(SOURCE_PRIVATE)
        and source['private_journal']['files']==SOURCE_FILES,'ACCEPTED_SOURCE_BYTE_IDENTITY')


def verify_approvals(plan):
    verify_map(plan['approval_sha256'])
    require(all(read(ROOT/name).get('passed') is True for name in APPROVALS),'PASSED_APPROVALS')


def source_snapshot():
    state=SOURCE_PRIVATE.lstat()
    require(SOURCE_PRIVATE.is_dir() and not SOURCE_PRIVATE.is_symlink()
        and SOURCE_PRIVATE.resolve()==SOURCE_PRIVATE and state.st_uid==os.getuid() and state.st_mode&0o777==0o700,'SOURCE_DIRECTORY')
    files={}
    for path in SOURCE_PRIVATE.iterdir():
        stat=path.lstat()
        require(path.name in SOURCE_FILES and path.is_file() and not path.is_symlink() and stat.st_uid==os.getuid()
            and stat.st_nlink==1 and stat.st_mode&0o777==0o600,'READ_ONLY_SOURCE_FILE')
        files[path.name]={'bytes':stat.st_size,'sha256':digest(path)}
    require(files==SOURCE_FILES,'ALL_THREE_SOURCE_FILES')
    return files


def private_stat(directory):
    directory=Path(directory)
    if not directory.exists():
        require(not directory.is_symlink(),'PRIVATE_ALIAS'); return 0
    require(directory.is_dir() and not directory.is_symlink() and directory.resolve()==directory
        and directory.stat().st_mode&0o777==0o700,'PRIVATE_DIRECTORY')
    logical=allocated=0
    for path in directory.iterdir():
        state=path.lstat()
        require(path.name in PRIVATE_NAMES and path.is_file() and not path.is_symlink() and state.st_uid==os.getuid()
            and state.st_nlink==1 and state.st_mode&0o777==0o600,'PRIVATE_FILE')
        require(state.st_size <= (ROW_CAP if path.name=='selected_rows.jsonl' else INVENTORY_CAP),'PRIVATE_FILE_CAP')
        logical+=state.st_size; allocated+=state.st_blocks*512
    require(logical<=PRIVATE_CAP and allocated+directory.stat().st_blocks*512<=PRIVATE_CAP,'PRIVATE_COMPLETE_CAP')
    return logical


def private_snapshot(directory):
    logical=private_stat(directory)
    return {'path':str(directory),'files':{path.name:{'bytes':path.stat().st_size,'sha256':digest(path)}
        for path in sorted(Path(directory).iterdir())},'logical_bytes':logical,
        'allocated_bytes':sum(path.stat().st_blocks*512 for path in Path(directory).iterdir())}


def resources(plan,extra=0,prelaunch=False):
    policy=read(ROOT/POLICY)
    phase=sum((ROOT/name).stat().st_size for name in PHASE_FILES if (ROOT/name).is_file())+extra
    project=sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())+extra
    future=PUBLIC_CAP-phase+sum(row['remaining_bytes'] for name,row in policy['open_phases'].items() if name!=PHASE)
    future+=policy['reserved_future_output_bytes']
    private=private_stat(PRIVATE); future_private=max(0,sum(policy['new_private_caches'].values())-private)
    free=shutil.disk_usage(ROOT).free
    memory=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    usage=resource.getrusage(resource.RUSAGE_SELF)
    require(0<=phase<=PUBLIC_CAP and project+future<policy['maximum_project_path_visible_bytes']
        and free-extra-future-future_private>=policy['minimum_filesystem_free_bytes']
        and memory>=LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
        and usage.ru_maxrss*1024<=LIMITS['RSS_bytes'] and usage.ru_utime+usage.ru_stime<60,'RESOURCES')
    return {'phase_bytes':phase,'project_bytes':project,'free_bytes':free,'MemAvailable_bytes':memory,
        'private_bytes':private,'remaining_public_reserve_bytes':future,'remaining_private_reserve_bytes':future_private}


def failure(code,error):
    raw=str(error).encode('utf-8',errors='replace')
    return {'code':code,'exception_type':type(error).__name__,'message':raw[:256].decode('utf-8',errors='ignore'),
        'message_sha256':hashlib.sha256(raw).hexdigest(),'message_truncated':len(raw)>256}


def write_private(path,payload,cap):
    path=Path(path); require(len(payload)<=cap and path.parent.resolve()==path.parent,'OUTPUT_CAP_OR_ALIAS')
    handle=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    with os.fdopen(handle,'wb') as stream:
        if stream.write(payload)!=len(payload): raise OSError('SHORT_OUTPUT_WRITE')
        stream.flush(); os.fsync(stream.fileno())
    return {'bytes':len(payload),'sha256':digest(path)}


def collect_rows(payload,path,progress,guard=lambda:None):
    handle=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    with os.fdopen(handle,'wb',buffering=0) as stream:
        def records():
            total=0
            for row in project_rows(payload):
                guard(); line=encoded(row)
                require(total+len(line)<=ROW_CAP,'SELECTED_ROWS_BYTE_CAP')
                if stream.write(line)!=len(line): raise OSError('SHORT_SELECTED_ROW_WRITE')
                total+=len(line); progress['rows_written']+=1
                yield row
        summary=summarize(records())
        stream.flush(); os.fsync(stream.fileno())
    require(progress['rows_written']==1931,'COMPLETE_SELECTED_ROW_COUNT')
    return summary


def finish_inventory(report,plan,protocol_sha):
    report['inventory_finalized']=False
    try:
        data=PRIVATE/'selected_rows.jsonl'
        inventory={'schema':'hipsc_turnover_census_inventory_v1','protocol_sha256':protocol_sha,
            'input_sha256':plan['input_sha256'],'metadata_contract_sha256':plan['metadata_contract_sha256'],
            'source_files':SOURCE_FILES,'rows_written':report['rows_written'],'census_completed':report['census_completed'],
            'summary_sha256':contract_digest(report['summary']) if report.get('summary') is not None else None,
            'data_file':{'bytes':data.stat().st_size,'sha256':digest(data)} if data.is_file() else None,
            'passed':report['passed'],'failure':report.get('failure')}
        write_private(PRIVATE/'inventory.json',encoded(inventory),INVENTORY_CAP)
        report['inventory_finalized']=True
    except Exception as error:
        report.update(passed=False,private_inventory_failure=failure('INVENTORY_FAILURE',error))
        report['failure']=report.get('failure') or {'code':'INVENTORY_FAILURE'}
    try: report['private_journal']=private_snapshot(PRIVATE)
    except Exception as error:
        report.update(passed=False,private_journal=None,private_snapshot_failure=failure('SNAPSHOT_FAILURE',error))
        report['failure']=report.get('failure') or {'code':'SNAPSHOT_FAILURE'}


def bounded_result(report):
    payload=encoded(report)
    if len(payload)<=RESULT_CAP: return report
    keys=('schema','protocol_sha256','metadata_contract_sha256','input_sha256','approval_sha256','rows_written',
        'census_completed','inventory_finalized','private_journal','private_inventory_failure','private_snapshot_failure',
        'source_preservation_failure','final_check_failure','all_input_pins_unchanged_after','all_source_files_unchanged_before_after')
    reduced={key:report[key] for key in keys if key in report}
    reduced.update(passed=False,failure={'code':'RESULT_CAP'},summary=None,full_candidate_bytes=len(payload),
        full_candidate_sha256=hashlib.sha256(payload).hexdigest(),biological_adoption=False)
    require(len(encoded(reduced))<=RESULT_CAP,'BOUNDED_RESULT_CAP')
    return reduced


def run(protocol,expected_sha):
    started=time.monotonic(); os.umask(0o077)
    os.sched_setaffinity(0,{0}); resource.setrlimit(resource.RLIMIT_CORE,(0,0)); resource.setrlimit(resource.RLIMIT_CPU,(60,60))
    require(digest(protocol)==expected_sha,'PROTOCOL_SHA')
    plan=read(protocol); require_plan(plan); authenticate(plan); verify_approvals(plan)
    require(contract_digest(contracts())==plan['metadata_contract_sha256'],'CONTRACT_SHA')
    require(not PRIVATE.exists() and not PRIVATE.is_symlink() and not (ROOT/RESULT).exists() and not (ROOT/RESULT).is_symlink(),'FRESH_STAGE')
    before=resources(plan,prelaunch=True); original=source_snapshot(); PRIVATE.mkdir(mode=0o700)
    report={'schema':'hipsc_turnover_census_result_v1','passed':False,'failure':None,'protocol_sha256':expected_sha,
        'input_sha256':plan['input_sha256'],'approval_sha256':plan['approval_sha256'],
        'metadata_contract_sha256':plan['metadata_contract_sha256'],'rows_written':0,'census_completed':False,'summary':None,
        'all_input_pins_unchanged_after':False,'all_source_files_unchanged_before_after':False,'resources_before':before,
        'biological_adoption':False,'new_HTTP_model_LP_ODE_fit_or_MCF10A_transfer':False}
    checked=[0.]
    def guard():
        usage=resource.getrusage(resource.RUSAGE_SELF)
        require(time.monotonic()-started<120 and usage.ru_utime+usage.ru_stime<60 and usage.ru_maxrss*1024<=536870912,'RUNTIME_LIMIT')
        if time.monotonic()-checked[0]>=1: resources(plan); checked[0]=time.monotonic()
    try:
        payload=(SOURCE_PRIVATE/'object_mmc5.xlsx').read_bytes()
        require(hashlib.sha256(payload).hexdigest()==SOURCE_FILES['object_mmc5.xlsx']['sha256'],'SOURCE_RAW_SHA')
        summary=collect_rows(payload,PRIVATE/'selected_rows.jsonl',report,guard)
        report.update(summary=summary,census_completed=True,passed=True)
    except Exception as error: report.update(passed=False,failure=failure('CENSUS_FAILURE',error))
    finish_inventory(report,plan,expected_sha)
    try:
        require(source_snapshot()==original,'SOURCE_FILES_CHANGED')
        report['all_source_files_unchanged_before_after']=True
    except Exception as error:
        report.update(passed=False,source_preservation_failure=failure('SOURCE_PRESERVATION_FAILURE',error))
        report['failure']=report.get('failure') or {'code':'SOURCE_PRESERVATION_FAILURE'}
    try:
        authenticate(plan); verify_approvals(plan); require(digest(protocol)==expected_sha,'PROTOCOL_CHANGED')
        report['all_input_pins_unchanged_after']=True
        guard(); report['resources_after']=resources(plan,extra=len(encoded(report)))
    except Exception as error:
        report.update(passed=False,final_check_failure=failure('FINAL_CHECK_FAILURE',error))
        report['failure']=report.get('failure') or {'code':'FINAL_CHECK_FAILURE'}
    report['elapsed_seconds']=time.monotonic()-started
    report=bounded_result(report)
    require(sum((ROOT/name).stat().st_size for name in PHASE_FILES if (ROOT/name).is_file())+len(encoded(report))<=PUBLIC_CAP,'HARD_PUBLIC_CAP')
    write_private(ROOT/RESULT,encoded(report),RESULT_CAP)
    print(json.dumps({'passed':report['passed'],'result_sha256':digest(ROOT/RESULT)}))
    return report['passed']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True); parser.add_argument('--sha256',required=True)
    arguments=parser.parse_args()
    raise SystemExit(0 if run(ROOT/arguments.run,arguments.sha256) else 1)
