"""Read complete SuppFig1 string/layout metadata, keeping numeric contents closed."""
import collections
import hashlib
import io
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
import zipfile

ROOT=Path(__file__).resolve().parents[1]
SELF='scripts/inspect_n2fxm_suppfig1_labels_v1.py'
TEST='tests/test_n2fxm_suppfig1_labels_v1.py'
NOTE='docs/N2FXM_SUPPFIG1_LABELS_V1_PLAN.md'
PHASE='n2fxm_suppfig1_labels_v1'
POLICY='results/resource_budget_phase_v113.json'
PLAN='models/n2fxm_suppfig1_labels_v1.json'
PEER='results/n2fxm_suppfig1_labels_prelaunch_review_v1.json'
RESULT='results/n2fxm_suppfig1_labels_v1.json'
FINDINGS='docs/N2FXM_SUPPFIG1_LABELS_V1_RESULT.md'
REVIEW='results/n2fxm_suppfig1_labels_saved_review_v1.json'
CLOSURE='results/n2fxm_suppfig1_labels_preservation_v1.json'
FILES=(SELF,TEST,NOTE,PLAN,PEER,RESULT,FINDINGS,REVIEW,CLOSURE)
PARENT_PLAN='models/n2fxm_label_headers_v1.json'
PARENT_RESULT='results/n2fxm_label_headers_v1.json'
PARENT_REVIEW='results/n2fxm_label_headers_saved_review_v1.json'
PARENT_CLOSURE='results/n2fxm_label_headers_preservation_v1.json'
INTAKE_RESULT='results/n2fxm_source_data_intake_v1.json'
PARSE_HELPER='scripts/inspect_n2fxm_label_headers_v1.py'
SNAPSHOT_HELPER='scripts/capture_n2fxm_source_data_v1.py'
FIXED={POLICY:'07aea25c4f2fddb05080567727b0a5ed04027ad2f698159797970d1a00efe474',
 PARENT_PLAN:'1c61d4c9e97ba5a432ad74b407466d8650c3a041a977d7f171ffb83d6bc5edd2',
 PARENT_RESULT:'d0dad92792f8214571431d97155c859d2543bd528069ac48653197fcbd40f8c7',
 PARENT_REVIEW:'ca9a569f0d08159b3c534bf876b2b54a2a2a976c0c38e83625d834d4f1ae8537',
 PARENT_CLOSURE:'a60f2c8e229056b1cf869a5abeb22fac8e38455fb2c24281e3583e65f002aefc',
 INTAKE_RESULT:'2623a6cc14d5ac9b7d885134b02f0c91f4a443d6674f84fcd207e8a0d615f610',
 PARSE_HELPER:'1b3d8b3f9837729ba1323a6d9d104c3552b13a24558a56363b750bd1f893b81c',
 SNAPSHOT_HELPER:'7789bb1b2f5b134a796f3fabfdddc7bac148d530e431cf7e39216fccdb41e4be'}
INPUTS=(*FIXED,SELF,TEST,NOTE)
CACHE=Path('/home/ubuntu/.cache/vhcell-n2fxm-source-data-intake-v1')
WORKBOOK='source_data.xlsx'
SHEET='xl/worksheets/sheet5.xml'
SST='xl/sharedStrings.xml'
M='http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
STRING_TYPES=('s','inlineStr','str')
EXPECTED={'stored_rows':453,'stored_cells':3180,'string_cells':36,'formula_cells':0,'type_counts':[['n',3144],['s',36]]}
LIMITS={'CPU_seconds':15,'work_wall_seconds':25,'whole_wall_seconds':30,'RSS_bytes':268435456,
 'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944,'CPU_affinity':[0],'core_limit':0}


def require(condition,code):
    if not condition:raise ValueError(code)

def encoded(value):return (json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def parse_json(payload):
    def unique(pairs):
        result={}
        for key,value in pairs:require(key not in result,'DUPLICATE_JSON_KEY');result[key]=value
        return result
    return json.loads(payload.decode('utf8'),object_pairs_hook=unique,
        parse_constant=lambda _:(_ for _ in ()).throw(ValueError('NONFINITE_JSON')))

def read(path):return parse_json(Path(path).read_bytes())

def failure(error):
    message=str(error);safe=0<len(message)<=100 and all(c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_' for c in message)
    return {'type':type(error).__name__,'code':message if safe else type(error).__name__,
        'detail_sha256':hashlib.sha256(message.encode('utf8',errors='replace')).hexdigest()}

def verify_map(mapping):
    for name,checksum in mapping.items():
        path=ROOT/name
        require(type(name) is str and not Path(name).is_absolute() and '..' not in Path(name).parts
            and path.resolve()==path and not path.is_symlink() and path.is_file()
            and type(checksum) is str and len(checksum)==64 and all(c in '0123456789abcdef' for c in checksum)
            and sha(path)==checksum,'PUBLIC_PIN')


def scan_sheet(payload,parse_xml,selected=None):
    """Own whole-sheet scan; frozen first-three-row helpers are never altered."""
    reading=selected is not None;expected={(x['row_ordinal'],x['cell_ordinal']):x for x in selected or []}
    require(not reading or len(expected)==len(selected),'DUPLICATE_SELECTION')
    rows=[];labels=[];types=collections.Counter();cell_count=0;formula_count=0
    current=None;row_number=0;cell_number=0;row_address=None;layout=None;capturing=False;capture_tag=None
    pieces=[];text_bytes=0;value_count=0;inline_count=0;mask=0;sheet_data=False
    def attr(attrs,name):
        value=attrs.get(name);require(value is None or len(value.encode('utf8'))<=64,'ATTRIBUTE_BOUND');return value
    def characters(value):
        nonlocal text_bytes
        text_bytes+=len(value.encode('utf8'));require(text_bytes<=4096,'SELECTED_LITERAL_BOUND');pieces.append(value)
    def start(tag,attrs,parents,parser):
        nonlocal current,row_number,cell_number,row_address,layout,capturing,capture_tag,pieces,text_bytes,value_count,inline_count,mask,sheet_data
        require(not capturing,'TEXT_LEAF_CHILD')
        if not parents:require(tag==M+'worksheet','WORKSHEET_ROOT')
        if tag==M+'sheetData':require(parents==(M+'worksheet',) and not sheet_data,'SHEET_DATA_LOCATION');sheet_data=True
        if tag==M+'row':
            require(parents==(M+'worksheet',M+'sheetData'),'ROW_LOCATION')
            row_number+=1;cell_number=0;row_address=attr(attrs,'r');layout=[row_address,[]]
        if tag==M+'c':
            require(parents==(M+'worksheet',M+'sheetData',M+'row') and current is None,'CELL_LOCATION')
            cell_number+=1;current={'row_ordinal':row_number,'cell_ordinal':cell_number,'row_address':row_address,
                'address':attr(attrs,'r'),'type':attr(attrs,'t'),'style':attr(attrs,'s'),'formula_present':False}
            pieces=[];text_bytes=0;value_count=0;inline_count=0;mask=0
            if reading and current['type'] in STRING_TYPES:require(expected.get((row_number,cell_number))==current,'SELECTED_METADATA_CHANGED')
        if current is not None and parents and parents[-1]==M+'c':
            if tag==M+'f':current['formula_present']=True;mask|=1
            if tag==M+'v':value_count+=1;mask|=2
            if tag==M+'is':inline_count+=1;mask|=4
        if not reading or current is None or current['type'] not in STRING_TYPES:return
        direct=tag==M+'v' and parents==(M+'worksheet',M+'sheetData',M+'row',M+'c') and current['type'] in ('s','str')
        inline=tag==M+'t' and current['type']=='inlineStr' and parents in (
            (M+'worksheet',M+'sheetData',M+'row',M+'c',M+'is'),(M+'worksheet',M+'sheetData',M+'row',M+'c',M+'is',M+'r'))
        if direct or inline:capturing=True;capture_tag=tag;parser.CharacterDataHandler=characters
    def end(tag,parents,parser):
        nonlocal current,capturing,capture_tag,cell_count,formula_count,layout
        if capturing and tag==capture_tag:parser.CharacterDataHandler=None;capturing=False;capture_tag=None
        if tag==M+'c':
            cell_count+=1;types[current['type']]+=1;formula_count+=int(current['formula_present'])
            layout[1].append([current['address'],current['type'],mask])
            if current['type'] in STRING_TYPES:
                require(not current['formula_present'],'SELECTED_FORMULA_FORBIDDEN')
                if reading:
                    text=''.join(pieces);kind=current['type'];index=None;token=None;literal=None
                    if kind=='s':
                        require(value_count==1 and inline_count==0 and re.fullmatch('[0-9]{1,16}',text) is not None,'SHARED_STRING_INDEX')
                        index=int(text);token=text
                    elif kind=='str':require(value_count==1 and inline_count==0,'STRING_VALUE_LOCATION');literal=text
                    else:require(inline_count==1 and value_count==0,'INLINE_STRING_LOCATION');literal=text
                    labels.append({**current,'shared_string_index':index,'source_index_token':token,'literal_text':literal})
                else:labels.append(dict(current))
            current=None
        if tag==M+'row':rows.append(layout);layout=None
    parse_xml(payload,start,end);require(sheet_data and current is None and layout is None,'WORKSHEET_COMPLETE')
    counts={'stored_rows':len(rows),'stored_cells':cell_count,'string_cells':len(labels),'formula_cells':formula_count,
        'type_counts':[[kind,types[kind]] for kind in sorted(types,key=encoded)]}
    require(cell_count<=10000 and len(labels)<=1024,'WHOLE_SHEET_COUNT_BOUND')
    if reading:
        observed=[{key:row[key] for key in expected[(row['row_ordinal'],row['cell_ordinal'])]} for row in labels]
        require(encoded(observed)==encoded(selected),'COMPLETE_SELECTION_CHANGED')
    return {'rows':rows,'labels':labels,'counts':counts}


def inspect_parts(sheet_payload,sst_payload,helpers,expected=EXPECTED):
    first=scan_sheet(sheet_payload,helpers['parse_xml'])
    require(encoded(first['counts'])==encoded(expected),'ACCEPTED_STRUCTURE_COUNTS')
    second=scan_sheet(sheet_payload,helpers['parse_xml'],first['labels'])
    require(encoded(second['rows'])==encoded(first['rows']) and encoded(second['counts'])==encoded(first['counts']),'COMPLETE_METADATA_CHANGED')
    indexes={row['shared_string_index'] for row in second['labels'] if row['type']=='s'}
    strings=helpers['read_referenced_strings'](sst_payload,indexes) if indexes else []
    byte_count=sum(len(row['text'].encode('utf8')) for row in strings)
    byte_count+=sum(len(row['literal_text'].encode('utf8')) for row in second['labels'] if row['literal_text'] is not None)
    require(byte_count<=32768,'COMPLETE_SELECTED_TEXT_BOUND')
    return {'schema':PHASE+'_core','sheet_name':'SuppFig1','part':SHEET,'row_fields':['row_address','cells'],
        'cell_fields':['address','type','presence_mask'],'presence_mask_bits':{'formula':1,'cached_v':2,'inline_is':4},
        **second,'referenced_shared_strings':strings,'selected_literal_UTF8_bytes':byte_count,
        'selection':'All stored rows/all columns/all explicitly typed s,inlineStr,str cells.',
        'semantic_classification_performed':False,'numeric_typed_cell_values_accessed':False,'numeric_measurement_casts':0,
        'cache_presence_is_measurement_presence':False,'formula_text_collected':False,'parameter_adoption':False}


def project_workbook(payload,index,helpers,expected=EXPECTED):
    require(type(payload) is bytes and len(payload)<=90200,'PACKAGE_BYTES')
    descriptors={row['name']:row for row in index};require(len(descriptors)==len(index) and all(n in descriptors for n in (SHEET,SST)),'SELECTED_DESCRIPTORS')
    require(sum(descriptors[n]['uncompressed_bytes'] for n in (SHEET,SST))<=524288,'SELECTED_XML_AGGREGATE')
    parts={};checked=[]
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        infos=archive.infolist();require(len(infos)==len(descriptors) and len({i.filename for i in infos})==len(infos),'CENTRAL_INDEX_COUNT')
        for info in infos:
            row=descriptors[info.filename]
            require((info.compress_type,info.compress_size,info.file_size,info.CRC)==(row['method'],row['compressed_bytes'],row['uncompressed_bytes'],row['CRC32']),'CENTRAL_INDEX_IDENTITY')
        for name in (SHEET,SST):
            row=descriptors[name];require(0<row['uncompressed_bytes']<=262144,'SELECTED_XML_BOUND')
            pieces=[];received=0
            with archive.open(name) as stream:
                while True:
                    block=stream.read(min(65536,row['uncompressed_bytes']+1-received))
                    if not block:break
                    received+=len(block);require(received<=row['uncompressed_bytes'],'SELECTED_XML_LENGTH');pieces.append(block)
            raw=b''.join(pieces)
            require(received==row['uncompressed_bytes'] and hashlib.sha256(raw).hexdigest()==row['uncompressed_sha256'],'SELECTED_XML_HASH')
            parts[name]=raw;checked.append({'name':name,'bytes':received,'sha256':row['uncompressed_sha256'],'CRC_and_EOF_verified':True})
    # Neither parser runs until BOTH registered members have authenticated.
    projection=inspect_parts(parts[SHEET],parts[SST],helpers,expected)
    projection['selected_XML_members']=checked;return projection


def bounded_result(report):
    payload=encoded(report)
    if len(payload)>81920:
        report={**report,'passed':False,'failure':{'code':'RESULT_CAP'},'pre_publication_failure':report.get('failure'),
            'projection':None,'complete_candidate_bytes':len(payload),'complete_candidate_sha256':hashlib.sha256(payload).hexdigest()}
        payload=encoded(report)
    require(len(payload)<=81920,'BOUNDED_FALSE_RESULT');return payload


def authenticate(plan,protocol_sha=None,peer_sha=None):
    require(type(plan) is dict and plan.get('status')=='FROZEN'
        and all(encoded(plan.get(key))==encoded(value) for key,value in profile_contract().items())
        and type(plan.get('input_sha256')) is dict and set(plan['input_sha256'])==set(INPUTS)
        and all(plan['input_sha256'].get(name)==checksum for name,checksum in FIXED.items()),'FROZEN_PLAN')
    verify_map(plan['input_sha256']);source=parent_evidence()
    if protocol_sha is not None:
        verify_map({PLAN:protocol_sha,PEER:peer_sha});peer=read(ROOT/PEER)
        require(peer.get('passed') is True and peer.get('protocol_sha256')==protocol_sha
            and peer.get('producer_sha256')==plan['input_sha256'][SELF],'PEER_BINDING')
    return source


def parent_evidence():
    source,review,closure,plan=(read(ROOT/name) for name in (PARENT_RESULT,PARENT_REVIEW,PARENT_CLOSURE,PARENT_PLAN))
    intake=read(ROOT/INTAKE_RESULT)
    require(source.get('passed') is True and source.get('failure') is None
        and source.get('all_source_files_unchanged_before_after') is True and source.get('all_public_pins_unchanged_after') is True
        and source.get('numeric_typed_cell_values_accessed') is False and source.get('numeric_measurement_casts')==0,'LABEL_SOURCE_ACCEPTED')
    require(review.get('passed') is True and review.get('source_stage_passed') is True
        and review.get('result_sha256')==FIXED[PARENT_RESULT] and review.get('protocol_sha256')==FIXED[PARENT_PLAN]
        and review.get('producer_sha256')==FIXED[PARSE_HELPER] and review.get('public_private_unchanged') is True
        and review.get('full_selection_equal') is True
        and review.get('projection_sha256')==hashlib.sha256(encoded(source['projection'])).hexdigest(),'LABEL_REVIEW_ACCEPTED')
    require(closure.get('preservation_passed') is True and closure.get('source_stage_passed') is True
        and closure.get('private_files_preserved') is True
        and encoded(closure.get('private_journal'))==encoded(source['private_journal'])
        and plan['input_sha256'].get(PARSE_HELPER)==FIXED[PARSE_HELPER]
        and plan['input_sha256'].get(SNAPSHOT_HELPER)==FIXED[SNAPSHOT_HELPER]
        and plan['input_sha256'].get(INTAKE_RESULT)==FIXED[INTAKE_RESULT]
        and plan['input_sha256'].get('results/n2fxm_workbook_structure_v1.json')=='35c818f8c7e738103065ba807a40a619ee67da23de04e58ff7cd73e986529203','PARENT_INPUT_LINKS')
    for name in (PARENT_PLAN,PARENT_RESULT,PARENT_REVIEW,PARSE_HELPER):
        descriptor=closure['entries'][name]
        require(descriptor['sha256']==FIXED[name] and descriptor['bytes']==(ROOT/name).stat().st_size,'SELECTED_PUBLIC_LINK')
    require(intake.get('passed') is True and intake.get('MD5_verified') is True
        and intake.get('all_private_files_unchanged_after') is True and intake.get('inventory_finalized') is True
        and encoded(intake['private_journal'])==encoded(source['private_journal'])
        and intake['ZIP_index'].get('all_members_CRC_and_EOF_verified') is True,'INTAKE_SOURCE_ACCEPTED')
    selected=[sheet for sheet in source['projection']['sheets'] if sheet['part']==SHEET]
    require(len(selected)==1 and selected[0]['name']=='SuppFig1','FIXED_SUPPFIG1_PART')
    return {'private_journal':source['private_journal'],'ZIP_index':intake['ZIP_index']}


def load_helpers():
    for name in (PARSE_HELPER,SNAPSHOT_HELPER):require(sha(ROOT/name)==FIXED[name],'PURE_HELPER_PIN')
    parser=runpy.run_path(str(ROOT/PARSE_HELPER),run_name='__immutable_pure_XML_helpers__')
    snapshot=runpy.run_path(str(ROOT/SNAPSHOT_HELPER),run_name='__immutable_snapshot_helper__')
    return {key:parser[key] for key in ('parse_xml','read_referenced_strings')},snapshot['snapshot']


def contracts():
    return {'schema':PHASE+'_contract','source_cache':str(CACHE),'source_workbook':WORKBOOK,'selected_XML_parts':[SHEET,SST],
        'expected_counts':EXPECTED,'selection':'Whole SuppFig1, every stored row/cell; all explicitly typed s/inlineStr/str strings.',
        'row_fields':['row_address','cells'],'cell_fields':['address','type','presence_mask'],
        'presence_mask_bits':{'formula':1,'cached_v':2,'inline_is':4},'stored_order':'Row/cell ordinals are implicit in full ordered sparse layout; label records retain explicit ordinals.',
        'cache_presence_is_measurement_presence':False,'semantic_classification_performed':False,
        'maximum_XML_member_bytes':262144,'maximum_selected_XML_bytes':524288,'all_both_hashes_before_any_parse':True,
        'metadata_before_text':'Complete metadata and expected counts before any selected worksheet string/index callback.',
        'text_scope':'Only string-typed cells; SST two-pass referenced si/t or si/r/t only, no phonetic/unreferenced callbacks.',
        'maximum_literal_UTF8_bytes':4096,'maximum_complete_selected_UTF8_bytes':32768,
        'helpers':{PARSE_HELPER:{'sha256':FIXED[PARSE_HELPER],'calls':['parse_xml(payload,start,end)','read_referenced_strings(payload,indexes)']},
            SNAPSHOT_HELPER:{'sha256':FIXED[SNAPSHOT_HELPER],'calls':['snapshot(cache)']}},
        'frozen_helpers_or_globals_mutated':False,'numeric_typed_cell_values_accessed':False,'numeric_measurement_casts':0,
        'new_HTTP_calls':0,'new_private_bytes':0,'parameter_adoption':False}


def profile_contract():
    return {'schema':PHASE,'limits':LIMITS,'contracts':contracts(),'phase_files':list(FILES),
        'maximum_complete_project_bytes':131072,'author_maximum_bytes':32768,'profiles_maximum_bytes':6144,
        'maximum_result_bytes':81920,'findings_maximum_bytes':4096,'review_maximum_bytes':2048,
        'closure_maximum_bytes':4096,'new_private_bytes':0,'result_path':RESULT,'peer_path':PEER}


def resources(plan,extra=0,prelaunch=False):
    policy=read(ROOT/POLICY)
    def size(names):return sum((ROOT/name).stat().st_size for name in names if (ROOT/name).is_file())
    require(size(FILES)+extra<=131072 and size((SELF,TEST,NOTE))<=32768 and size((PLAN,PEER))<=6144
        and size((RESULT,))+extra<=81920 and size((FINDINGS,))<=4096 and size((REVIEW,))<=2048
        and size((CLOSURE,))<=4096,'PHASE_PARTITIONS')
    remaining=sum(row['remaining_bytes'] for row in policy['open_phases'].values())+policy['reserved_future_output_bytes']
    remaining+=sum(policy['new_private_caches'].values())
    memory=next(int(row.split()[1])*1024 for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:'))
    usage=resource.getrusage(resource.RUSAGE_SELF)
    require(PHASE in policy['open_phases'] and policy['project_upper_bound_after_remaining']<policy['maximum_project_path_visible_bytes']
        and policy['filesystem_free_lower_bound_after_all_reserves']>=policy['minimum_filesystem_free_bytes']
        and shutil.disk_usage(ROOT).free-remaining-extra>=policy['minimum_filesystem_free_bytes']
        and memory>=LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
        and usage.ru_maxrss*1024<=LIMITS['RSS_bytes'] and usage.ru_utime+usage.ru_stime<15,'RESOURCE_ENVELOPE')


def main(protocol_sha,peer_sha):
    started=time.monotonic();os.umask(0o077);os.sched_setaffinity(0,{0})
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(15,15))
    def expired(*_):raise TimeoutError('WORK_OR_WHOLE_DEADLINE')
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,max(.001,started+25-time.monotonic()))
    verify_map({PLAN:protocol_sha,PEER:peer_sha});plan=read(ROOT/PLAN);source=authenticate(plan,protocol_sha,peer_sha)
    require(os.getuid()==1000 and not (ROOT/RESULT).exists() and not (ROOT/RESULT).is_symlink(),'FRESH_OWNED_RESULT')
    resources(plan,prelaunch=True);helpers,source_snapshot=load_helpers()
    report={'schema':PHASE+'_result','passed':False,'failure':None,'protocol_sha256':protocol_sha,'peer_sha256':peer_sha,
        'input_sha256':plan['input_sha256'],'projection':None,'private_journal':None,
        'all_public_pins_unchanged_after':False,'all_source_files_unchanged_before_after':False,
        'new_HTTP_calls':0,'new_private_bytes':0,'semantic_classification_performed':False,
        'numeric_typed_cell_values_accessed':False,'numeric_measurement_casts':0,'formula_text_collected':False,
        'rendering_calls':0,'workbook_edits':0,'workbook_exports':0,'calibration_adopted':False}
    try:
        before=source_snapshot(CACHE);require(encoded(before)==encoded(source['private_journal']),'ORIGINAL_SOURCE_JOURNAL')
        report['private_journal']=before;payload=(CACHE/WORKBOOK).read_bytes()
        require(len(payload)==before['files'][WORKBOOK]['bytes'] and hashlib.sha256(payload).hexdigest()==before['files'][WORKBOOK]['sha256'],'RAW_WORKBOOK_IDENTITY')
        projection=project_workbook(payload,source['ZIP_index']['entries'],helpers)
        report.update(passed=True,projection=projection)
    except Exception as error:report['passed']=False;report['failure']=failure(error)
    signal.setitimer(signal.ITIMER_REAL,max(.001,min(5,started+30-time.monotonic())))
    try:
        authenticate(plan,protocol_sha,peer_sha);report['all_public_pins_unchanged_after']=True
        require(encoded(source_snapshot(CACHE))==encoded(report['private_journal']),'SOURCE_PRESERVATION')
        report['all_source_files_unchanged_before_after']=True;resources(plan);require(time.monotonic()-started<30,'WHOLE_WALL')
    except Exception as error:
        report['passed']=False;report['final_check_failure']=failure(error)
        if report['failure'] is None:report['failure']=report['final_check_failure']
    report['elapsed_seconds']=time.monotonic()-started;publication=bounded_result(report)
    try:resources(plan,len(publication))
    except Exception as error:
        report['passed']=False;report['final_publication_failure']=failure(error)
        if report['failure'] is None:report['failure']=report['final_publication_failure']
        publication=bounded_result(report)
    require(time.monotonic()-started<30,'FINAL_PUBLICATION_WALL')
    descriptor=os.open(ROOT/RESULT,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    with os.fdopen(descriptor,'wb') as stream:
        require(stream.write(publication)==len(publication),'SHORT_WRITE');stream.flush();os.fsync(stream.fileno())
    print(json.dumps({'passed':json.loads(publication)['passed'],'result_sha256':sha(ROOT/RESULT)}))


if __name__=='__main__':main(*sys.argv[1:])
