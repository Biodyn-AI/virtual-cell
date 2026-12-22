"""Root-gated, read-only H4:N114 token census; no model/volume adoption."""
from collections import Counter
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import runpy
import shutil
import signal
import sys
import time
from xml.parsers import expat
import zipfile

ROOT=Path(__file__).resolve().parents[1]
PHASE='n2fxm_mcf10a_s1m_numeric_v1'
SELF='scripts/inspect_n2fxm_mcf10a_s1m_numeric_v1.py'
TEST='tests/test_n2fxm_mcf10a_s1m_numeric_v1.py'
NOTE='docs/N2FXM_MCF10A_S1M_NUMERIC_V1_PLAN.md'
PLAN='models/n2fxm_mcf10a_s1m_numeric_v1.json'
PEER='results/n2fxm_mcf10a_s1m_numeric_prelaunch_review_v1.json'
RESULT='results/n2fxm_mcf10a_s1m_numeric_v1.json'
FINDINGS='docs/N2FXM_MCF10A_S1M_NUMERIC_V1_RESULT.md'
REVIEW='results/n2fxm_mcf10a_s1m_numeric_saved_review_v1.json'
CLOSURE='results/n2fxm_mcf10a_s1m_numeric_preservation_v1.json'
FILES=(SELF,TEST,NOTE,PLAN,PEER,RESULT,FINDINGS,REVIEW,CLOSURE)
POLICY='results/resource_budget_phase_v118.json'
HELPER='scripts/capture_n2fxm_source_data_v1.py'
INTAKE='results/n2fxm_source_data_intake_v1.json'
LABEL_PLAN='models/n2fxm_suppfig1_labels_v1.json'
LABEL_RESULT='results/n2fxm_suppfig1_labels_v1.json'
LABEL_REVIEW='results/n2fxm_suppfig1_labels_saved_review_v1.json'
LABEL_CLOSURE='results/n2fxm_suppfig1_labels_preservation_v1.json'
SI_RESULT='results/n2fxm_supplement_v1.json'
SI_REVIEW='results/n2fxm_supplement_saved_review_v1.json'
SI_CLOSURE='results/n2fxm_supplement_preservation_v1.json'
SI_FINDINGS='docs/N2FXM_SUPPLEMENT_V1_RESULT.md'
FIXED={
    POLICY:'5997957f696af7137889a38fd817a655105736debc38d2af7db1b0ade6eb1d93',
    HELPER:'7789bb1b2f5b134a796f3fabfdddc7bac148d530e431cf7e39216fccdb41e4be',
    INTAKE:'2623a6cc14d5ac9b7d885134b02f0c91f4a443d6674f84fcd207e8a0d615f610',
    LABEL_PLAN:'9d107278d69f9741d0f97060b5c0def975cbe89c74b92d017c3b9e5d1c9b0015',
    LABEL_RESULT:'09006fcb1a5f06eb1ab2ece0e405805b77fa563e77dd8add19970f8b316024d7',
    LABEL_REVIEW:'9f3c3aff4d98a20440609ce0d09f59fc8233d713391a936db7425e2bcd35b912',
    LABEL_CLOSURE:'9f2650ae83814fa613a55c4d207e10416619a8171c600d39df5bf7a289f312da',
    SI_RESULT:'c22e81251707a07c68c9bc57c9ccd4ffa8342a744ec3690073857b34258e07d6',
    SI_REVIEW:'ecd1a3f26399340ebeffd446e956a8fbd9ebb56d2ccbe5c6bc8ffea1793907ea',
    SI_CLOSURE:'cc5ceea27994b4e91ea1350e77ee819def49588989366a7cd66bb6f14b6c2ba2',
    SI_FINDINGS:'8d1f59c62a343fa50767fb32b2f610167fabf29d08afd99b3cb5297c4fae1083'}
INPUTS=(*FIXED,SELF,TEST,NOTE)
CACHE=Path('/home/ubuntu/.cache/vhcell-n2fxm-source-data-intake-v1')
SOURCE_FILES={
    'inventory.json':{'bytes':5550,'sha256':'3ea3ff9b1ccf7a8f1a462ed1cbc0c7b5f009066e09490d4218264edbe269b958','mode':384},
    'manifest.json':{'bytes':1868,'sha256':'d54afe81f72f9f2d2c6aa17a70b2e2f1250d7f5e7d515a8f4a2f16e17279609d','mode':384},
    'source_data.xlsx':{'bytes':90199,'sha256':'9f6843e6242dc1e7ba83f127fad18a192606176659f3feea71e2293bd1753c5c','mode':384}}
MEMBER={'name':'xl/worksheets/sheet5.xml','method':8,'compressed_bytes':39940,'uncompressed_bytes':212487,
        'CRC32':1424810986,'uncompressed_sha256':'bf9411a10f571ce9bd13846dd90a1f212d8ab3daae6278707a21a8677e8b979b'}
COLUMNS=('H','I','J','K','L','M','N')
LABELS=('Time (min)','Cyto','Cyto-err','Nuc','Nuc-err','Ratio','Ratio-err')
ADDRESSES=tuple(column+str(row) for row in range(4,115) for column in COLUMNS)
ISSUES={'empty':1,'decimal_grammar':2,'exponent_bound':4}
LIMITS={'CPU_seconds':15,'work_wall_seconds':25,'whole_wall_seconds':30,'RSS_bytes':268435456,
        'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944,'CPU_affinity':[0],'core_limit':0}
Q='http://schemas.openxmlformats.org/spreadsheetml/2006/main|'


def require(condition,code):
    if not condition:raise ValueError(code)


def encoded(value):
    return (json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()


def sha(payload):return hashlib.sha256(payload).hexdigest()


def read_json(payload):
    def unique(pairs):
        value={}
        for key,item in pairs:require(key not in value,'DUPLICATE_JSON_KEY');value[key]=item
        return value
    return json.loads(payload,object_pairs_hook=unique,parse_constant=lambda _:require(False,'NONFINITE_JSON'))


def failure(error):
    text=str(error);kind=type(error).__name__[:40]
    code=text if 0<len(text)<=100 and all(c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789' for c in text) else kind
    return {'type':kind,'code':code,'detail_sha256':sha(text.encode(errors='replace'))}


def walk(payload,collect=False):
    """The first pass has no character handler. The second selects only target v."""
    require(type(payload) is bytes and 0<len(payload)<=262144 and b'\x00' not in payload,'XML_BYTES')
    parser=expat.ParserCreate('UTF-8',namespace_separator='|')
    stack=[];records=[];values=[];row_attrs=None;cell_attrs=None;selected=False
    current=None;chunks=[];token_bytes=0;last_row=0;last_column=0;sheet_data=0
    def denied(*_):raise ValueError('XML_DTD_ENTITY_FORBIDDEN')
    def declaration(version,encoding,standalone):
        require(encoding is None or encoding.upper() in ('UTF-8','UTF8'),'XML_ENCODING')
    def characters(text):
        nonlocal token_bytes
        token_bytes+=len(text.encode('utf8'));require(token_bytes<=128,'TOKEN_BYTE_CAP');chunks.append(text)
    def start(tag,attrs):
        nonlocal row_attrs,cell_attrs,selected,current,chunks,token_bytes,last_row,last_column,sheet_data
        if not stack:require(tag==Q+'worksheet','WORKSHEET_ROOT')
        if tag==Q+'sheetData':
            require(stack==[Q+'worksheet'] and sheet_data==0,'DIRECT_UNIQUE_SHEET_DATA');sheet_data+=1
        elif tag==Q+'row':
            require(stack==[Q+'worksheet',Q+'sheetData'],'DIRECT_ROW')
            address=attrs.get('r');require(type(address) is str and re.fullmatch('[1-9][0-9]{0,8}',address),'ROW_ADDRESS')
            number=int(address);require(number>last_row,'ROW_ORDER');last_row=number;last_column=0;row_attrs=dict(attrs)
        elif tag==Q+'c':
            require(stack==[Q+'worksheet',Q+'sheetData',Q+'row'],'DIRECT_CELL')
            match=re.fullmatch('([A-Z]{1,3})([1-9][0-9]{0,8})',attrs.get('r',''))
            require(match is not None and int(match[2])==last_row,'CELL_ADDRESS')
            column=0
            for letter in match[1]:column=26*column+ord(letter)-64
            require(column>last_column,'CELL_ORDER');last_column=column;cell_attrs=dict(attrs)
            selected=4<=last_row<=114 and match[1] in COLUMNS
            if selected:
                current=[row_attrs['r'],dict(row_attrs),dict(attrs),0,0,0];records.append(current)
                require(attrs.get('t')=='n','SELECTED_NUMERIC_TYPE')
        elif selected and stack[-1:]==[Q+'v']:
            raise ValueError('NESTED_VALUE_MARKUP')
        elif selected and stack[-1:]==[Q+'c'] and tag in (Q+'f',Q+'v',Q+'is'):
            index={Q+'f':3,Q+'v':4,Q+'is':5}[tag];current[index]+=1
            if collect and tag==Q+'v':
                chunks=[];token_bytes=0;parser.CharacterDataHandler=characters
        stack.append(tag)
    def end(tag):
        nonlocal selected,cell_attrs,row_attrs
        require(stack and stack[-1]==tag,'XML_STACK')
        if tag==Q+'v' and selected and collect:
            parser.CharacterDataHandler=None;values.append((cell_attrs['r'],''.join(chunks)))
        if tag==Q+'c':selected=False;cell_attrs=None
        if tag==Q+'row':row_attrs=None
        stack.pop()
    parser.StartElementHandler=start;parser.EndElementHandler=end;parser.XmlDeclHandler=declaration
    parser.StartDoctypeDeclHandler=denied;parser.EntityDeclHandler=denied;parser.ExternalEntityRefHandler=denied
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    parser.Parse(payload,True)
    require(sheet_data==1 and [r[2]['r'] for r in records]==list(ADDRESSES),'COMPLETE_777_COORDINATES')
    require(all(r[3:]==[0,1,0] for r in records),'FORMULA_CACHE_INLINE_BARRIER')
    return records,values


def read_values(payload,metadata):
    records,values=walk(payload,True)
    require(encoded(records)==encoded(metadata) and [r[0] for r in values]==list(ADDRESSES),'SAME_IMMUTABLE_XML')
    return dict(values)


def decimal_value(token):
    require(type(token) is str and len(token.encode('utf8'))<=128,'TOKEN_BYTE_CAP')
    if token=='':return None,ISSUES['empty']
    match=re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE]([+-]?[0-9]+))?',token)
    if match is None:return None,ISSUES['decimal_grammar']
    if match[1] is not None and abs(int(match[1]))>100:return None,ISSUES['exponent_bound']
    return Fraction(token),0


def project_numeric(payload,value_reader=None):
    metadata,_=walk(payload)
    # Only a complete, formula-free metadata pass enables any selected text.
    tokens=(value_reader or read_values)(payload,metadata)
    require(set(tokens)==set(ADDRESSES),'ALL_SELECTED_TOKENS')
    rows=[];numbers=[[] for _ in COLUMNS];status=[Counter() for _ in COLUMNS]
    for row in range(4,115):
        values=[tokens[c+str(row)] for c in COLUMNS];masks=[]
        for index,token in enumerate(values):
            number,issue=decimal_value(token);numbers[index].append(number);masks.append(issue)
            if issue:status[index][next(name for name,mask in ISSUES.items() if mask==issue)]+=1
        rows.append([str(row),values,masks])
    columns=[]
    for index,(column,label) in enumerate(zip(COLUMNS,LABELS)):
        valid=[n for n in numbers[index] if n is not None];complete=len(valid)==111
        columns.append({'column':column,'label':label,'rows':111,'valid_rows':len(valid),'invalid_rows':111-len(valid),
            'negative_rows':sum(n<0 for n in valid),'zero_rows':sum(n==0 for n in valid),'positive_rows':sum(n>0 for n in valid),
            'issue_counts':dict(sorted(status[index].items())),
            'minimum':str(min(valid)) if complete else None,'maximum':str(max(valid)) if complete else None})
    valid_times=all(n is not None for n in numbers[0]);nonincreasing=[]
    if valid_times:
        nonincreasing=[[str(i+4),str(i+5)] for i,(a,b) in enumerate(zip(numbers[0],numbers[0][1:])) if b<=a]
    common={k:v for k,v in metadata[0][2].items() if all(record[2].get(k)==v for record in metadata)}
    def counts(items):return [[k,n] for k,n in sorted(Counter(items).items(),key=lambda row:encoded(row[0]))]
    return {'schema':PHASE+'_projection','range':'H4:N114','cohort':'MCF10-A','row_fields':['row','values','issue_masks'],
        'rows_count':111,'cells':777,'column_order':list(COLUMNS),'labels':list(LABELS),'issue_masks':ISSUES,'rows':rows,
        'metadata':{'digest_record_fields':['row','row_attributes','cell_attributes','f_count','v_count','is_count'],
            'all_selected_attributes_sha256':sha(encoded(metadata)),'common_cell_attributes':common,
            'type_counts':counts(r[2].get('t') for r in metadata),'style_counts':counts(r[2].get('s') for r in metadata),
            'formula_cells':sum(r[3]>0 for r in metadata),'cached_cells':sum(r[4]>0 for r in metadata),'inline_string_cells':sum(r[5]>0 for r in metadata)},
        'columns':columns,'time_order':{'all_time_values_valid':valid_times,'strictly_increasing':not nonincreasing if valid_times else None,
            'nonincreasing_adjacent_rows':nonincreasing},
        'numeric_validation_passed':all(c['invalid_rows']==0 for c in columns) and valid_times and not nonincreasing}


def checked_snapshot(cache,snapshotter,expected_files):
    value=snapshotter(cache)
    require(set(value['files'])==set(expected_files) and all(all(value['files'][n].get(k)==v for k,v in row.items())
        for n,row in expected_files.items()),'ALL_THREE_SOURCE_IDENTITIES')
    return value


def read_member(path,member):
    with zipfile.ZipFile(path) as archive:
        matching=[item for item in archive.infolist() if item.filename==member['name']]
        require(len(matching)==1,'UNIQUE_SELECTED_MEMBER');item=matching[0]
        require(not item.flag_bits&1 and item.compress_type==member['method'] and item.compress_size==member['compressed_bytes']
            and item.file_size==member['uncompressed_bytes']<=262144 and item.CRC==member['CRC32'],'MEMBER_METADATA')
        with archive.open(item) as stream:
            payload=stream.read(item.file_size+1);require(len(payload)==item.file_size and not stream.read(1),'MEMBER_CRC_EOF')
    require(sha(payload)==member['uncompressed_sha256'],'MEMBER_SHA_BEFORE_PARSE');return payload


def inspect_sources(cache,snapshotter,expected_files=SOURCE_FILES,member=MEMBER,projector=project_numeric):
    report={'passed':False,'failure':None,'projection_completed':False,'numeric_validation_passed':False,
            'projection':None,'source_snapshot':None,'all_source_files_unchanged_before_after':False}
    before=None
    try:
        before=checked_snapshot(cache,snapshotter,expected_files);report['source_snapshot']=before
        projection=projector(read_member(cache/'source_data.xlsx',member));report['projection']=projection
        report['projection_completed']=True;report['numeric_validation_passed']=projection['numeric_validation_passed']
        report['projection_sha256']=sha(encoded(projection));report['projection_bytes']=len(encoded(projection))
        require(projection['numeric_validation_passed'],'NUMERIC_VALIDATION');report['passed']=True
    except Exception as error:report['passed']=False;report['failure']=failure(error)
    finally:
        try:
            after=checked_snapshot(cache,snapshotter,expected_files)
            require(before is not None and encoded(after)==encoded(before),'SOURCE_CHANGED_OR_BEFORE_UNAVAILABLE')
            report['all_source_files_unchanged_before_after']=True
        except Exception as error:
            report['passed']=False;report['source_preservation_failure']=failure(error)
            if report['failure'] is None:report['failure']=report['source_preservation_failure']
    return report


def bounded_result(report):
    payload=encoded(report)
    if len(payload)>131072:
        report={**report,'passed':False,'failure':{'code':'RESULT_CAP'},'pre_publication_failure':report.get('failure'),
            'projection':None,'projection_omitted':True,'complete_candidate_bytes':len(payload),'complete_candidate_sha256':sha(payload)}
        payload=encoded(report)
    require(len(payload)<=131072,'BOUNDED_FALSE_RESULT');return payload


def profile_contract():
    return {'schema':PHASE,'limits':LIMITS,'phase_files':list(FILES),'input_paths':list(INPUTS),
        'maximum_complete_project_bytes':196608,'author_maximum_bytes':32768,'profiles_maximum_bytes':8192,
        'maximum_result_bytes':131072,'findings_maximum_bytes':8192,'review_maximum_bytes':8192,'closure_maximum_bytes':8192,
        'result_path':RESULT,'peer_path':PEER,'new_private_bytes':0,'new_HTTP_calls':0,'model_or_fit_calls':0,
        'source_cache':{'path':str(CACHE),'files':SOURCE_FILES,'snapshot_helper_sha256':FIXED[HELPER]},'selected_member':MEMBER,
        'range':'H4:N114','cohort':'MCF10-A','rows':111,'cells':777,'column_order':list(COLUMNS),'labels':list(LABELS),
        'native_units':['min','µm³','µm³','µm³','µm³','dimensionless','dimensionless'],
        'numeric_limits':{'UTF8_bytes_per_token':128,'absolute_explicit_exponent':100,'issue_masks':ISSUES},
        'validation':'All777 exact finite ASCII decimal parses and111 strictly increasing times. Signs are descriptive only.',
        'semantic_context':{'source':SI_FINDINGS,'panel':'Supplementary Figure1m','band':'mean ± SD','MCF10_A_cells':109,
            'independent_experiments_at_least':3,'frame_interval_minutes':10,'per_time_n_known':False,
            'literal_error_writer_formula_verified':False,'mean_ratio_is_ratio_of_means_required':False},
        'no_filter_smoothing_interpolation_normalization_or_fitting':True,'volume_or_parameter_adoption':False,
        'aqueous_volume_proven':False,'held_out_prediction_claimed':False}


def verify_map(mapping):
    require(type(mapping) is dict,'PIN_MAP')
    for name,digest in mapping.items():
        path=ROOT/name
        require(type(name) is str and not Path(name).is_absolute() and '..' not in Path(name).parts
            and path.resolve()==path and path.is_file() and not path.is_symlink()
            and type(digest) is str and re.fullmatch('[0-9a-f]{64}',digest) and sha(path.read_bytes())==digest,'PUBLIC_PIN')


def authenticate(plan,protocol_sha=None,peer_sha=None):
    require(plan.get('status')=='FROZEN' and all(encoded(plan.get(k))==encoded(v) for k,v in profile_contract().items())
        and set(plan.get('input_sha256',{}))==set(INPUTS) and all(plan['input_sha256'].get(k)==v for k,v in FIXED.items()),'FROZEN_PROFILE')
    verify_map(plan['input_sha256'])
    if protocol_sha is not None:
        verify_map({PLAN:protocol_sha,PEER:peer_sha});peer=read_json((ROOT/PEER).read_bytes())
        require(peer.get('passed') is True and peer.get('protocol_sha256')==protocol_sha
            and peer.get('producer_sha256')==plan['input_sha256'][SELF],'PEER_BINDING')
    # Public accepted records link context and raw identities; no ancestral body opens.
    intake=read_json((ROOT/INTAKE).read_bytes());label=read_json((ROOT/LABEL_RESULT).read_bytes())
    review=read_json((ROOT/LABEL_REVIEW).read_bytes());closure=read_json((ROOT/LABEL_CLOSURE).read_bytes())
    require(intake['passed'] is True and intake['MD5_verified'] is True and label['passed'] is True
        and review['passed'] is True and closure['preservation_passed'] is True
        and review['result_sha256']==closure['result_sha256']==FIXED[LABEL_RESULT]
        and closure['review_sha256']==FIXED[LABEL_REVIEW] and closure['protocol_sha256']==FIXED[LABEL_PLAN]
        and label['protocol_sha256']==FIXED[LABEL_PLAN] and review['protocol_sha256']==FIXED[LABEL_PLAN]
        and label['private_journal']==closure['private_journal']==intake['private_journal'],'ACCEPTED_LABEL_GRAPH')
    require(next(e for e in intake['ZIP_index']['entries'] if e['name']==MEMBER['name'])==dict(MEMBER,directory=False)
        and all(all(intake['private_journal']['files'][n].get(k)==v for k,v in row.items()) for n,row in SOURCE_FILES.items()),'ACCEPTED_SOURCE_DESCRIPTOR')
    si=read_json((ROOT/SI_RESULT).read_bytes());si_review=read_json((ROOT/SI_REVIEW).read_bytes());si_closure=read_json((ROOT/SI_CLOSURE).read_bytes())
    require(si['passed'] is True and si_review['passed'] is True and si_closure['passed'] is True
        and si_review['result_sha256']==si_closure['capture_result_sha256']==FIXED[SI_RESULT]
        and si_closure['capture_integrity_review_sha256']==FIXED[SI_REVIEW]
        and si_closure['findings_sha256']==FIXED[SI_FINDINGS] and si_review['PDF_identity']==si['PDF_identity'],'ACCEPTED_SI_CONTEXT')


def load_snapshot():
    require(sha((ROOT/HELPER).read_bytes())==FIXED[HELPER],'SNAPSHOT_HELPER_SHA')
    return runpy.run_path(str(ROOT/HELPER),run_name='held_explicit_source_snapshot')['snapshot']


def resources(extra=0,prelaunch=False):
    def size(names):return sum((ROOT/n).stat().st_size for n in names if (ROOT/n).is_file())
    require(size(FILES)+extra<=196608 and size((SELF,TEST,NOTE))<=32768 and size((PLAN,PEER))<=8192
        and size((RESULT,))+extra<=131072 and all(size((n,))<=8192 for n in (FINDINGS,REVIEW,CLOSURE)),'PUBLIC_PARTITIONS')
    policy=read_json((ROOT/POLICY).read_bytes());future=sum(r['remaining_bytes'] for r in policy['open_phases'].values())
    future+=policy['reserved_future_output_bytes']+sum(policy['new_private_caches'].values())
    memory=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    usage=resource.getrusage(resource.RUSAGE_SELF)
    require(PHASE in policy['open_phases'] and policy['project_upper_bound_after_remaining']<policy['maximum_project_path_visible_bytes']
        and shutil.disk_usage(ROOT).free-future-extra>=policy['minimum_filesystem_free_bytes']
        and memory>=LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
        and usage.ru_maxrss*1024<=268435456 and usage.ru_utime+usage.ru_stime<15,'RESOURCE_ENVELOPE')


def write_new(path,payload):
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    with os.fdopen(fd,'wb') as stream:
        require(stream.write(payload)==len(payload),'SHORT_WRITE');stream.flush();os.fsync(stream.fileno())


def main(protocol_sha,peer_sha):
    started=time.monotonic();os.umask(0o077);os.sched_setaffinity(0,{0})
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(15,15))
    def whole_deadline():signal.setitimer(signal.ITIMER_REAL,max(.001,started+30-time.monotonic()))
    def expired(*_):
        whole_deadline()  # Keep the original whole deadline live during failure preservation.
        raise TimeoutError('WORK_OR_WHOLE_DEADLINE')
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,max(.001,started+25-time.monotonic()))
    verify_map({PLAN:protocol_sha,PEER:peer_sha});plan=read_json((ROOT/PLAN).read_bytes());authenticate(plan,protocol_sha,peer_sha)
    require(os.getuid()==1000 and not (ROOT/RESULT).exists() and not (ROOT/RESULT).is_symlink(),'FRESH_RESULT')
    resources(prelaunch=True);snapshotter=load_snapshot()
    report={'schema':PHASE+'_result','protocol_sha256':protocol_sha,'peer_sha256':peer_sha,'input_sha256':plan['input_sha256'],
        'passed':False,'failure':None,'projection':None,'projection_completed':False,'numeric_validation_passed':False,
        'all_source_files_unchanged_before_after':False,'all_public_pins_unchanged_after':False,
        'new_private_bytes':0,'new_HTTP_calls':0,'model_or_fit_calls':0,'workbook_edits_or_exports':0,
        'volume_or_parameter_adoption':False,'held_out_prediction_claimed':False,'SEM_conversion_performed':False}
    try:report.update(inspect_sources(CACHE,snapshotter))
    except Exception as error:report['passed']=False;report['failure']=failure(error)
    finally:whole_deadline()
    try:
        authenticate(plan,protocol_sha,peer_sha);report['all_public_pins_unchanged_after']=True
        resources();require(time.monotonic()-started<30,'WHOLE_WALL')
    except Exception as error:
        report['passed']=False;report['final_check_failure']=failure(error)
        if report['failure'] is None:report['failure']=report['final_check_failure']
    report['elapsed_seconds']=time.monotonic()-started;payload=bounded_result(report)
    try:resources(len(payload))
    except Exception as error:
        report['passed']=False;report['final_publication_failure']=failure(error)
        if report['failure'] is None:report['failure']=report['final_publication_failure']
        payload=bounded_result(report)
    require(time.monotonic()-started<30,'PUBLICATION_WALL');write_new(ROOT/RESULT,payload)
    passed=read_json(payload)['passed'];print(json.dumps({'passed':passed,'result_sha256':sha(payload)}));return passed


if __name__=='__main__':
    require(len(sys.argv)==3,'Use PLAN_SHA PEER_SHA')
    raise SystemExit(0 if main(*sys.argv[1:]) else 1)
