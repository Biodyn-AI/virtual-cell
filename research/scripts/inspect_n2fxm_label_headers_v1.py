"""Publish a fixed mechanical string projection without header classification."""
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
import xml.parsers.expat as expat
import zipfile

ROOT=Path(__file__).resolve().parents[1]
SELF='scripts/inspect_n2fxm_label_headers_v1.py'
TEST='tests/test_n2fxm_label_headers_v1.py'
NOTE='docs/N2FXM_LABEL_HEADERS_V1_PLAN.md'
PHASE='n2fxm_label_headers_v1'
POLICY='results/resource_budget_phase_v112.json'
PLAN='models/n2fxm_label_headers_v1.json'
PEER='results/n2fxm_label_headers_prelaunch_review_v1.json'
RESULT='results/n2fxm_label_headers_v1.json'
FINDINGS='docs/N2FXM_LABEL_HEADERS_V1_RESULT.md'
REVIEW='results/n2fxm_label_headers_saved_review_v1.json'
CLOSURE='results/n2fxm_label_headers_preservation_v1.json'
FILES=(SELF,TEST,NOTE,PLAN,PEER,RESULT,FINDINGS,REVIEW,CLOSURE)
PARENT_PLAN='models/n2fxm_workbook_structure_v1.json'
PARENT_RESULT='results/n2fxm_workbook_structure_v1.json'
PARENT_REVIEW='results/n2fxm_workbook_structure_saved_review_v1.json'
PARENT_CLOSURE='results/n2fxm_workbook_structure_preservation_v1.json'
INTAKE_RESULT='results/n2fxm_source_data_intake_v1.json'
HELPER='scripts/capture_n2fxm_source_data_v1.py'
FIXED={POLICY:'9b575a4301bcabd7dda455989134ad5830495de0a3f0b8fa97f62aaf6750f182',
 PARENT_PLAN:'9880bb3723f77c4f756997e381f050dee675a4b9d5098ec387e0fd7ff06d497b',
 PARENT_RESULT:'35c818f8c7e738103065ba807a40a619ee67da23de04e58ff7cd73e986529203',
 PARENT_REVIEW:'8b51e22cede37d294f2e37c201830c2d3ca6214b13b1d610993739eab1c0cb56',
 PARENT_CLOSURE:'2c22c4049c262d27dcfa07ee60af210b97604d3b09ba6b68cc820a3b225a0f9e',
 INTAKE_RESULT:'2623a6cc14d5ac9b7d885134b02f0c91f4a443d6674f84fcd207e8a0d615f610',
 HELPER:'7789bb1b2f5b134a796f3fabfdddc7bac148d530e431cf7e39216fccdb41e4be'}
INPUTS=(*FIXED,SELF,TEST,NOTE)
CACHE=Path('/home/ubuntu/.cache/vhcell-n2fxm-source-data-intake-v1')
WORKBOOK='source_data.xlsx'
SST='xl/sharedStrings.xml'
M='http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
STRING_TYPES=('s','inlineStr','str')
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


def parse_xml(payload,opened,closed):
    require(type(payload) is bytes and 0<len(payload)<=262144 and b'\x00' not in payload,'XML_BYTES')
    parser=expat.ParserCreate(namespace_separator='}');stack=[];elements=0
    def forbidden(*_):raise ValueError('DTD_OR_ENTITY_FORBIDDEN')
    def declaration(version,encoding,standalone):
        require(encoding is None or encoding.lower().replace('-','')=='utf8','XML_ENCODING')
    parser.StartDoctypeDeclHandler=forbidden;parser.EntityDeclHandler=forbidden;parser.ExternalEntityRefHandler=forbidden
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER);parser.XmlDeclHandler=declaration
    def start(tag,attrs):
        nonlocal elements
        elements+=1;require(elements<=100000 and len(stack)<64 and len(attrs)<=32,'XML_STRUCTURE_BOUND')
        opened(tag,attrs,tuple(stack),parser);stack.append(tag)
    def end(tag):
        require(stack and stack[-1]==tag,'XML_STACK');closed(tag,tuple(stack),parser);stack.pop()
    # Neither the first pass nor an unselected text region receives a callback.
    parser.StartElementHandler=start;parser.EndElementHandler=end
    parser.Parse(payload,True);require(not stack and parser.CharacterDataHandler is None,'XML_COMPLETE')


def short_attribute(attrs,name):
    value=attrs.get(name);require(value is None or len(value.encode('utf8'))<=64,'ATTRIBUTE_BOUND');return value


def walk_worksheet(payload,selected=None):
    reading=selected is not None;expected={(x['row_ordinal'],x['cell_ordinal']):x for x in selected or []}
    require(not reading or len(expected)==len(selected),'DUPLICATE_SELECTED_CELL')
    records=[];row_number=0;cell_number=0;row_address=None;current=None;eligible=False
    value_count=0;inline_count=0;pieces=[];text_bytes=0;capturing=False;capture_tag=None;sheet_data_seen=False
    def characters(value):
        nonlocal text_bytes
        text_bytes+=len(value.encode('utf8'));require(text_bytes<=4096,'SELECTED_LITERAL_BOUND');pieces.append(value)
    def start(tag,attrs,parents,parser):
        nonlocal row_number,cell_number,row_address,current,eligible,value_count,inline_count,pieces,text_bytes,capturing,capture_tag,sheet_data_seen
        require(not capturing,'TEXT_LEAF_CHILD')
        if not parents:require(tag==M+'worksheet','WORKSHEET_ROOT')
        if tag==M+'sheetData':
            require(parents==(M+'worksheet',) and not sheet_data_seen,'SHEET_DATA_LOCATION');sheet_data_seen=True
        if tag==M+'row':
            require(parents==(M+'worksheet',M+'sheetData'),'ROW_LOCATION')
            row_number+=1;cell_number=0;row_address=short_attribute(attrs,'r')
        if tag==M+'c':
            require(parents==(M+'worksheet',M+'sheetData',M+'row') and current is None,'CELL_LOCATION')
            cell_number+=1
            current={'row_ordinal':row_number,'cell_ordinal':cell_number,'row_address':row_address,
                'address':short_attribute(attrs,'r'),'type':short_attribute(attrs,'t'),'style':short_attribute(attrs,'s'),'formula_present':False}
            eligible=row_number<=3 and current['type'] in STRING_TYPES
            value_count=0;inline_count=0;pieces=[];text_bytes=0
            if reading and eligible:require(expected.get((row_number,cell_number))==current,'SELECTED_METADATA_CHANGED')
        if current is not None and parents and parents[-1]==M+'c':
            if tag==M+'f':current['formula_present']=True
            if tag==M+'v':value_count+=1
            if tag==M+'is':inline_count+=1
        if not reading or not eligible:return
        direct_value=tag==M+'v' and parents==(M+'worksheet',M+'sheetData',M+'row',M+'c') and current['type'] in ('s','str')
        inline_text=tag==M+'t' and current['type']=='inlineStr' and parents in (
            (M+'worksheet',M+'sheetData',M+'row',M+'c',M+'is'),
            (M+'worksheet',M+'sheetData',M+'row',M+'c',M+'is',M+'r'))
        if direct_value or inline_text:
            capturing=True;capture_tag=tag;parser.CharacterDataHandler=characters
    def end(tag,stack,parser):
        nonlocal current,eligible,capturing,capture_tag
        if capturing and tag==capture_tag:
            parser.CharacterDataHandler=None;capturing=False;capture_tag=None
        if tag==M+'c':
            if eligible:
                require(not current['formula_present'],'SELECTED_FORMULA_FORBIDDEN')
                if reading:
                    text=''.join(pieces);kind=current['type'];index=None;token=None;literal=None
                    if kind=='s':
                        require(value_count==1 and inline_count==0 and re.fullmatch('[0-9]{1,16}',text) is not None,'SHARED_STRING_INDEX')
                        index=int(text);token=text
                    elif kind=='str':
                        require(value_count==1 and inline_count==0,'STRING_VALUE_LOCATION');literal=text
                    else:
                        require(inline_count==1 and value_count==0,'INLINE_STRING_LOCATION');literal=text
                    records.append({**current,'shared_string_index':index,'source_index_token':token,'literal_text':literal})
                else:records.append(dict(current))
            current=None;eligible=False
    parse_xml(payload,start,end);require(sheet_data_seen and current is None,'WORKSHEET_COMPLETE')
    if reading:
        observed=[{key:row[key] for key in expected[(row['row_ordinal'],row['cell_ordinal'])]} for row in records]
        require(encoded(observed)==encoded(selected),'COMPLETE_SELECTION_CHANGED')
    require(len(records)<=4096,'SELECTED_CELL_BOUND');return records


def select_worksheet(payload):return walk_worksheet(payload)


def read_selected_cells(payload,selected):return walk_worksheet(payload,selected)


def scan_sst(payload,indexes=None):
    count=0;active=None;capturing=False;pieces=[];text_bytes=0;records=[]
    def characters(value):
        nonlocal text_bytes
        text_bytes+=len(value.encode('utf8'));require(text_bytes<=4096,'SELECTED_LITERAL_BOUND');pieces.append(value)
    def start(tag,attrs,parents,parser):
        nonlocal count,active,capturing,pieces,text_bytes
        require(not capturing,'TEXT_LEAF_CHILD')
        if not parents:require(tag==M+'sst','SST_ROOT')
        if tag==M+'si':
            require(parents==(M+'sst',) and active is None,'SST_ITEM_LOCATION')
            active=count;count+=1;require(count<=100000,'SST_COUNT_BOUND');pieces=[];text_bytes=0
        if indexes is not None and active in indexes and tag==M+'t' and parents in (
                (M+'sst',M+'si'),(M+'sst',M+'si',M+'r')):
            capturing=True;parser.CharacterDataHandler=characters
    def end(tag,stack,parser):
        nonlocal active,capturing
        if capturing and tag==M+'t':parser.CharacterDataHandler=None;capturing=False
        if tag==M+'si':
            if indexes is not None and active in indexes:records.append({'index':active,'text':''.join(pieces)})
            active=None
    parse_xml(payload,start,end);require(active is None,'SST_COMPLETE');return count,records


def read_referenced_strings(payload,indexes):
    require(type(indexes) is set and all(type(i) is int and i>=0 for i in indexes),'SST_INDEX_SET')
    count,_=scan_sst(payload)  # No text handler in the entire first SST pass.
    require(all(index<count for index in indexes),'SST_INDEX_RANGE')
    repeated,records=scan_sst(payload,indexes)
    require(repeated==count and {row['index'] for row in records}==indexes,'COMPLETE_SST_SELECTION')
    return records


def project_labels(payload,index,sheets):
    require(type(payload) is bytes and len(payload)<=90200 and 0<len(sheets)<=6,'PACKAGE_BYTES')
    descriptors={row['name']:row for row in index};require(len(descriptors)==len(index),'INDEX_DUPLICATE')
    worksheet_names=[row['part'] for row in sheets]
    require(len(set(worksheet_names))==len(worksheet_names) and all(re.fullmatch('xl/worksheets/sheet[1-6]\\.xml',n) for n in worksheet_names),'WORKSHEET_SCOPE')
    require(all(n in descriptors for n in worksheet_names) and SST in descriptors,'SELECTED_XML_DESCRIPTORS')
    require(sum(descriptors[n]['uncompressed_bytes'] for n in worksheet_names)+descriptors.get(SST,{}).get('uncompressed_bytes',0)<=524288,'SELECTED_XML_AGGREGATE')
    checked=[];parts={}
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        infos=archive.infolist();require(len(infos)==len(descriptors) and len({i.filename for i in infos})==len(infos),'CENTRAL_INDEX_COUNT')
        for info in infos:
            expected=descriptors[info.filename]
            require((info.compress_type,info.compress_size,info.file_size,info.CRC)==(expected['method'],expected['compressed_bytes'],expected['uncompressed_bytes'],expected['CRC32']),'CENTRAL_INDEX_IDENTITY')
        def load(name):
            descriptor=descriptors[name];require(0<descriptor['uncompressed_bytes']<=262144,'SELECTED_XML_BOUND')
            pieces=[];received=0
            with archive.open(name) as stream:
                while True:
                    block=stream.read(min(65536,descriptor['uncompressed_bytes']+1-received))
                    if not block:break
                    received+=len(block);require(received<=descriptor['uncompressed_bytes'],'SELECTED_XML_LENGTH');pieces.append(block)
            raw=b''.join(pieces)
            require(received==descriptor['uncompressed_bytes'] and hashlib.sha256(raw).hexdigest()==descriptor['uncompressed_sha256'],'SELECTED_XML_HASH')
            checked.append({'name':name,'bytes':received,'sha256':descriptor['uncompressed_sha256'],'CRC_and_EOF_verified':True});return raw
        # All six worksheet parts and SST bytes are authenticated before any parse.
        for name in worksheet_names:parts[name]=load(name)
        parts[SST]=load(SST)
        selections={name:select_worksheet(parts[name]) for name in worksheet_names}
        selected={name:read_selected_cells(parts[name],selections[name]) for name in worksheet_names}
        indexes={row['shared_string_index'] for rows in selected.values() for row in rows if row['type']=='s'}
        referenced=[]
        if indexes:
            referenced=read_referenced_strings(parts[SST],indexes)
    total_text=sum(len(row['text'].encode('utf8')) for row in referenced)
    total_text+=sum(len(row['literal_text'].encode('utf8')) for rows in selected.values() for row in rows if row['literal_text'] is not None)
    require(total_text<=32768,'COMPLETE_SELECTED_TEXT_BOUND')
    return {'schema':PHASE+'_core','projection_kind':'mechanical_string_projection',
        'sheets':[{'name':sheet['name'],'part':sheet['part'],'selected_cells':selected[sheet['part']]} for sheet in sheets],
        'selected_cell_count':sum(len(rows) for rows in selected.values()),'referenced_shared_strings':referenced,
        'unique_referenced_string_count':len(referenced),'selected_literal_UTF8_bytes':total_text,'selected_XML_members':checked,
        'semantic_header_classification_performed':False,'numeric_looking_strings_remain_literal':True,
        'numeric_typed_cell_values_accessed':False,'numeric_measurement_casts':0,'formula_text_collected':False,
        'unselected_SST_character_data_callbacks':0,'first_SST_pass_character_data_callbacks':0,'parameter_adoption':False}


def bounded_result(report):
    payload=encoded(report)
    if len(payload)>24576:
        report={**report,'passed':False,'failure':{'code':'RESULT_CAP'},'pre_publication_failure':report.get('failure'),'projection':None,
            'complete_candidate_bytes':len(payload),'complete_candidate_sha256':hashlib.sha256(payload).hexdigest()}
        payload=encoded(report)
    require(len(payload)<=24576,'BOUNDED_FALSE_RESULT');return payload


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

def main(protocol_sha,peer_sha):
    started=time.monotonic();os.umask(0o077);os.sched_setaffinity(0,{0})
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(15,15))
    def expired(*_):raise TimeoutError('WORK_OR_WHOLE_DEADLINE')
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,max(.001,started+25-time.monotonic()))
    verify_map({PLAN:protocol_sha,PEER:peer_sha});plan=read(ROOT/PLAN);source=authenticate(plan,protocol_sha,peer_sha)
    require(os.getuid()==1000 and not (ROOT/RESULT).exists() and not (ROOT/RESULT).is_symlink(),'FRESH_OWNED_RESULT')
    resources(plan,prelaunch=True)
    # Import only the SHA-authenticated immutable utility, never its main or capture.
    helper=ROOT/HELPER;require(sha(helper)==FIXED[HELPER],'SNAPSHOT_HELPER_PIN')
    source_snapshot=runpy.run_path(str(helper),run_name='__snapshot_only__')['snapshot']
    report={'schema':PHASE+'_result','passed':False,'failure':None,'protocol_sha256':protocol_sha,'peer_sha256':peer_sha,
        'input_sha256':plan['input_sha256'],'projection':None,'private_journal':None,
        'all_public_pins_unchanged_after':False,'all_source_files_unchanged_before_after':False,
        'new_HTTP_calls':0,'new_private_bytes':0,'mechanical_string_projection':True,'semantic_header_classification_performed':False,
        'numeric_typed_cell_values_accessed':False,'formula_text_collected':False,'numeric_measurement_casts':0,
        'rendering_calls':0,'workbook_edits':0,'workbook_exports':0,'calibration_adopted':False}
    try:
        before=source_snapshot(CACHE)
        require(encoded(before)==encoded(source['private_journal']),'ORIGINAL_SOURCE_JOURNAL')
        report['private_journal']=before;payload=(CACHE/WORKBOOK).read_bytes()
        require(len(payload)==before['files'][WORKBOOK]['bytes'] and hashlib.sha256(payload).hexdigest()==before['files'][WORKBOOK]['sha256'],'RAW_WORKBOOK_IDENTITY')
        projection=project_labels(payload,source['ZIP_index']['entries'],source['selected_sheets'])
        report.update(passed=True,projection=projection)
    except Exception as error:report['passed']=False;report['failure']=failure(error)
    signal.setitimer(signal.ITIMER_REAL,max(.001,min(5,started+30-time.monotonic())))
    try:
        authenticate(plan,protocol_sha,peer_sha);report['all_public_pins_unchanged_after']=True
        require(encoded(source_snapshot(CACHE))==encoded(report['private_journal']),'SOURCE_PRESERVATION')
        report['all_source_files_unchanged_before_after']=True;resources(plan)
        require(time.monotonic()-started<30,'WHOLE_WALL')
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


def parent_evidence():
    source,review,closure,plan=(read(ROOT/name) for name in (PARENT_RESULT,PARENT_REVIEW,PARENT_CLOSURE,PARENT_PLAN))
    intake=read(ROOT/INTAKE_RESULT)
    require(source.get('passed') is True and source.get('failure') is None
        and source.get('all_source_files_unchanged_before_after') is True
        and source.get('all_public_pins_unchanged_after') is True and source.get('cell_values_accessed') is False,'STRUCTURE_SOURCE_ACCEPTED')
    require(review.get('passed') is True and review.get('source_stage_passed') is True
        and review.get('result_sha256')==FIXED[PARENT_RESULT] and review.get('protocol_sha256')==FIXED[PARENT_PLAN]
        and review.get('producer_sha256')==plan['input_sha256']['scripts/inspect_n2fxm_workbook_structure_v1.py']
        and review.get('public_private_unchanged') is True and review.get('all_counts_and_prefix_metadata_equal') is True
        and review.get('structure_sha256')==hashlib.sha256(encoded(source['structure'])).hexdigest(),'STRUCTURE_REVIEW_ACCEPTED')
    require(closure.get('preservation_passed') is True and closure.get('source_stage_passed') is True
        and closure.get('independent_integrity_review_passed') is True and closure.get('private_files_preserved') is True
        and encoded(closure.get('private_journal'))==encoded(source['private_journal'])
        and plan['input_sha256'].get(INTAKE_RESULT)==FIXED[INTAKE_RESULT]
        and plan['input_sha256'].get(HELPER)==FIXED[HELPER],'STRUCTURE_CLOSURE_ACCEPTED')
    for name in (PARENT_PLAN,PARENT_RESULT,PARENT_REVIEW):
        descriptor=closure['entries'][name]
        require(descriptor['sha256']==FIXED[name] and descriptor['bytes']==(ROOT/name).stat().st_size,'SELECTED_PUBLIC_LINK')
    require(intake.get('passed') is True and intake.get('failure') is None and intake.get('MD5_verified') is True
        and intake.get('all_private_files_unchanged_after') is True and intake.get('inventory_finalized') is True
        and encoded(intake['private_journal'])==encoded(source['private_journal']),'INTAKE_SOURCE_ACCEPTED')
    index=intake['ZIP_index'];sheets=source['structure']['sheets']
    require(index.get('all_members_CRC_and_EOF_verified') is True and index.get('entry_count')==14
        and len(sheets)==6 and review.get('selected_XML_parts')==8 and review.get('sheets')==6,'PARENT_PARTS')
    return {'private_journal':source['private_journal'],'ZIP_index':index,
        'selected_sheets':[{'name':row['name'],'part':row['part']} for row in sheets]}


def contracts():
    return {'schema':PHASE+'_contract','source_cache':str(CACHE),'source_workbook':WORKBOOK,
        'selection':'All typed s/inlineStr/str cells in first3 stored rows of all6 sheets, all columns, stored order.',
        'selected_formula':'Fail whole projection before value callbacks. No formula text collected.',
        'selected_worksheet_text':'Second pass only selected s/v index, str/v string and inlineStr direct is/t or is/r/t.',
        'SST_text':'First pass no text callback. Second pass callback installed only referenced si/t or si/r/t; no phonetics.',
        'maximum_XML_member_bytes':262144,'maximum_selected_XML_bytes':524288,'maximum_selected_cells_per_sheet':4096,
        'all_seven_XML_hashes_verified_before_any_parse':True,
        'maximum_literal_UTF8_bytes':4096,'maximum_complete_selected_UTF8_bytes':32768,
        'shared_string_projection':'Preserve raw index token and structural integer index; resolve each referenced index once.',
        'strings':'Literal XML character data, including empty/whitespace/numeric-looking strings, no strip/split/alias/casts.',
        'semantic_header_classification_performed':False,'numeric_typed_cell_values_accessed':False,
        'numeric_measurement_casts':0,'new_HTTP_calls':0,'new_private_bytes':0,'parameter_adoption':False,
        'snapshot_helper':{'path':HELPER,'sha256':FIXED[HELPER],'call':'snapshot(cache); explicit argument, unchanged globals'}}


def profile_contract():
    return {'schema':PHASE,'limits':LIMITS,'contracts':contracts(),'phase_files':list(FILES),
        'maximum_complete_project_bytes':81920,'author_maximum_bytes':40960,'profiles_maximum_bytes':6144,
        'maximum_result_bytes':24576,'findings_maximum_bytes':4096,'review_maximum_bytes':2048,
        'closure_maximum_bytes':4096,'new_private_bytes':0,'result_path':RESULT,'peer_path':PEER}


def resources(plan,extra=0,prelaunch=False):
    policy=read(ROOT/POLICY)
    def size(names):return sum((ROOT/name).stat().st_size for name in names if (ROOT/name).is_file())
    require(size(FILES)+extra<=81920 and size((SELF,TEST,NOTE))<=40960 and size((PLAN,PEER))<=6144
        and size((RESULT,))+extra<=24576 and size((FINDINGS,))<=4096 and size((REVIEW,))<=2048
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


if __name__=='__main__':main(*sys.argv[1:])
